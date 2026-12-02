# 似然、加权与设计空间
:label:`sec_diffusion-design-space`

在前面几节中，我们用对噪声或速度目标的未加权平方误差训练了扩散模型和流匹配模型，并通过它们的样本来评估。与 :numref:`chap_gans` 中的对抗模型不同，扩散模型还会为数据点赋予概率密度。:citet:`sohl2015deep` 和 :citet:`ho2020denoising` 表明，反向马尔可夫链定义了一个潜变量模型，其证据下界（evidence lower bound，ELBO）可分解为跨噪声水平的噪声预测回归的加权和，而概率流 ODE 则通过瞬时变量变换公式给出了精确的对数似然 :cite:`song2021score`。

此外，:citet:`Kingma.Salimans.Poole.ea.2021` 和 :citet:`Kingma.Gao.2023` 表明，当用对数信噪比 $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 来表述时，每一种标准的扩散与流匹配目标都归结为同一个由函数 $w(\lambda)$ 加权的噪声预测误差积分。除了这种损失加权之外，:citet:`Karras.Aittala.Aila.ea.2022`（EDM）还把输入/输出预条件与训练噪声水平分布视为独立的设计维度。本节中，我们推导离散与连续的 ELBO，在三模态混合分布上比较精确的流似然与各类边界，按照各目标隐含的对数信噪比权重 $w(\lambda)$ 将它们统一起来，并在 Fashion-MNIST 上进行受控的单因素消融实验。

```{.python .input #design-space-likelihood-weighting-and-the-design-space}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #design-space-likelihood-weighting-and-the-design-space}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #design-space-likelihood-weighting-and-the-design-space-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 似然下界

让我们首先把 :numref:`sec_diffusion-gaussian-paths` 中的链写成生成模型并给出其似然的下界；这样噪声回归便会自然浮现。

### 作为潜变量模型的链

前向链的第 $k$ 步会收缩当前点并加入噪声，$\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$，这些步骤复合成一次高斯抽样，$\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$，其中 $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$、$\sigma_k^2 = 1 - \alpha_k^2$：即在时刻 $t_k = k/T$ 处的 VP 路径。我们用 $q$ 表示这条前向链的各个分布。生成模型则通过习得的高斯步骤将它反向运行，

$$
\begin{aligned}
p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) &= p(\mathbf{x}_T) \prod_{k=1}^{T} p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k), \\
p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k) &= \mathcal{N}\big(\boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k),\, \nu_k \mathbf{I}\big),
\end{aligned}
$$
:eqlabel:`eq_diffusion-reverse-chain`

其中 $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$，均值 $\boldsymbol\mu_{\boldsymbol\theta}$ 由网络计算，方差 $\nu_k$ 固定（$\sigma_k$ 仍是路径的噪声尺度）。

$\mathbf{x}_0$ 的密度是这个联合分布对潜变量 $\mathbf{x}_{1:T}$ 的积分，即对 $T$ 份数据空间的积分，我们无法计算它。潜变量上的任意分布 $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ 都能把它变成期望，$p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$，而由于对数函数是凹的，平均值的对数至少等于对数的平均值（詹森不等式）。对于负对数似然，这给出了一个上界，

$$
\begin{aligned}
-\log p_{\boldsymbol\theta}(\mathbf{x}_0)
&= -\log \mathbb{E}_{q}\!\left[\frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] \\
&\le \mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\!\left[-\log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] =: L(\mathbf{x}_0).
\end{aligned}
$$
:eqlabel:`eq_diffusion-elbo`

这就是变分推断（:numref:`sec_mdl-latent-em-elbo`）中的*证据下界*（ELBO）取相反符号后的结果。在大多数潜变量模型中，$q$ 需要被学习以逼近真实的后验；而这里前向链直接提供了它，无需学习。不等式的间隙为 $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$，因此当习得的反向链在给定 $\mathbf{x}_0$ 时能够沿原路追溯前向链，该界便是紧的。对数据进行平均后，该界至少为交叉熵 $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$，所以丢掉某个模式的模型会在该模式的每个数据点上付出代价。

为了比较这两条链，我们代入它们的因子分解：上面 $p_{\boldsymbol\theta}$ 的乘积，以及 $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$，从而把这个界拆成每一步一项：

$$
L(\mathbf{x}_0) = \mathbb{E}_q\Big[-\log p(\mathbf{x}_T) - \sum_{k=1}^{T} \log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k)}{q(\mathbf{x}_k \mid \mathbf{x}_{k-1})}\Big].
$$
:eqlabel:`eq_diffusion-elbo-steps`

第 $k$ 项目前还不能看作散度，因为习得的步骤是从 $\mathbf{x}_k$ 到 $\mathbf{x}_{k-1}$，而前向步骤方向相反。贝叶斯法则将前向步骤反转过来。根据马尔可夫性质，当我们同时以 $\mathbf{x}_0$ 为条件时它并不改变，于是

$$
\begin{aligned}
q(\mathbf{x}_k \mid \mathbf{x}_{k-1}) &= q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0) \\
&= \frac{q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0)\, q(\mathbf{x}_k \mid \mathbf{x}_0)}{q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)}.
\end{aligned}
$$

将其代入 $k \ge 2$ 的情形，边缘概率之比会连锁相消，$\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$，其分子恰好抵消了 $k = 1$ 处剩下的前向步骤。每个余下的对数在期望意义上都是一个散度：

$$
\begin{aligned}
L(\mathbf{x}_0)
&= \underbrace{D_{\textrm{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0) \,\|\, p(\mathbf{x}_T)\big)}_{L_T} \\
&\quad + \sum_{k=2}^{T} \underbrace{\mathbb{E}_q\, D_{\textrm{KL}}\big(q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k)\big)}_{L_{k-1}} \\
&\quad + \underbrace{\mathbb{E}_q\big[-\log p_{\boldsymbol\theta}(\mathbf{x}_0 \mid \mathbf{x}_1)\big]}_{L_0}.
\end{aligned}
$$
:eqlabel:`eq_diffusion-elbo-terms`

*先验项* $L_T$ 检验链是否终止于采样器起始的高斯分布，*去噪项* $L_{k-1}$ 将每个习得的步骤与*前向后验*（在已知干净点时第 $k$ 步的逆过程）相比较，而*重构项* $L_0$ 则评估最后一步。以 $\mathbf{x}_0$ 为条件使前向后验变得可计算：作为关于 $\mathbf{x}_{k-1}$ 的两个高斯（前向步骤与 $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$）的乘积，它仍是高斯的（习题 :exref:`ex_design-space-forward-posterior` 要求完成配方），

$$
\begin{aligned}
q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) &= \mathcal{N}\big(\tilde{\boldsymbol\mu}_k, \tilde\beta_k \mathbf{I}\big), \qquad
\tilde\beta_k = \frac{\beta_k\, \sigma_{k-1}^2}{\sigma_k^2}, \\
\tilde{\boldsymbol\mu}_k &= \frac{\alpha_{k-1}\beta_k}{\sigma_k^2}\, \mathbf{x}_0 + \frac{\sqrt{1 - \beta_k}\, \sigma_{k-1}^2}{\sigma_k^2}\, \mathbf{x}_k.
\end{aligned}
$$
:eqlabel:`eq_diffusion-posterior`

均值是干净点与噪声点对 $\mathbf{x}_{k-1}$ 所在位置的加权平均，方差则小于前向步骤的 $\beta_k$：知道两端就能把中间确定下来。

先验项和去噪项都在比较高斯分布，因此用一个公式即可计算。对于 $d$ 维各向同性高斯分布，

$$
\begin{aligned}
&D_{\textrm{KL}}\big(\mathcal{N}(\mathbf{m}_1, v_1 \mathbf{I}) \,\|\, \mathcal{N}(\mathbf{m}_2, v_2 \mathbf{I})\big) \\
&\qquad = \frac{d}{2}\Big(\frac{v_1}{v_2} - 1 - \log\frac{v_1}{v_2}\Big) + \frac{\|\mathbf{m}_1 - \mathbf{m}_2\|^2}{2 v_2},
\end{aligned}
$$
:eqlabel:`eq_diffusion-gauss-kl`

这是 :numref:`subsec_gan_fit` 中公式的一个特例。第一项惩罚错误的方差，第二项惩罚错误的均值，并以第二个方差为单位来衡量。

每一项有多大？最小的情形可以手算。取一个坐标，数据来自 $\mathcal{N}(0, 1)$，一条 $T = 2$ 步的链满足 $\beta_1 = \beta_2 = \tfrac12$，于是 $\alpha_1^2 = \tfrac12$、$\alpha_2^2 = \tfrac14$，并采用最优的习得均值。先验项把链的终点 $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ 与 $\mathcal{N}(0, 1)$ 比较，等于 $x_0^2/8 + 0.019$，平均为 $0.144$：两大步之后 $x_0$ 仍残留不少。第二步的前向后验均值为 $\tfrac{\sqrt 2}{3}(x_0 + x_2)$、方差为 $\tilde\beta_2 = \tfrac13$，而最优的习得步骤用基于 $x_2$ 的最佳猜测替换该均值中的 $x_0$，其不确定性仍有 $\tfrac34$ 的方差。取 $\nu_k = \beta_k$（前向步骤自身的方差），期望的界为

$$
\mathbb{E}\, L = \underbrace{0.144}_{L_2} + \underbrace{0.203}_{L_1} + \underbrace{1.072}_{L_0} = 1.419 = \tfrac12 \log(2\pi e),
$$

这正是 $\mathcal{N}(0, 1)$ 的真实负对数似然：对于高斯数据和这些方差，两步就足以使该界精确。重构项最容易验证。给定 $x_1$，干净点仍有 $\tfrac12$ 的方差不确定性，恰好等于 $\nu_1$，所以 $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$。若改用 $\nu_2 = \tilde\beta_2$，$L_1$ 增大到 $0.25$，界则变为 $1.466$。其中的原因值得记住。前向后验知道 $x_0$，所以方差小；而从 $x_2$ 出发的习得步骤不知道，其方差必须把这份不确定性也包含进来。当 $T = 1000$ 时，先验项几乎为零，每一步都很小，训练信号主要由去噪项承担。

### 从边界到加权回归

每个去噪项都在比较两个方差与网络无关的高斯分布，因此根据 :eqref:`eq_diffusion-gauss-kl`，只有均值之间的距离涉及 $\boldsymbol\theta$：

$$
L_{k-1} = \mathbb{E}_q\Big[\frac{1}{2\nu_k} \big\|\tilde{\boldsymbol\mu}_k(\mathbf{x}_k, \mathbf{x}_0) - \boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k)\big\|^2\Big] + \textrm{const},
$$
:eqlabel:`eq_diffusion-mean-matching`

其中当 $\nu_k = \tilde\beta_k$ 时常数项消失：每一步都要求网络给出前向后验的均值。

网络不必直接输出该均值。将 $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ 代入 :eqref:`eq_diffusion-posterior`，并利用 $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$，$\mathbf{x}_k$ 的系数合并为 $1/\sqrt{1 - \beta_k}$，于是均值变为

$$
\tilde{\boldsymbol\mu}_k = \frac{1}{\sqrt{1 - \beta_k}}\Big(\mathbf{x}_k - \frac{\beta_k}{\sigma_k}\, \boldsymbol\epsilon\Big).
$$
:eqlabel:`eq_diffusion-posterior-mean-eps`

对于接收 $\mathbf{x}_k$ 和 $k$ 的网络来说，这里除 $\boldsymbol\epsilon$ 外的一切都是已知的，所以我们让它预测噪声，并以同样的方式构造其均值，

$$
\boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k) = \frac{1}{\sqrt{1 - \beta_k}}\Big(\mathbf{x}_k - \frac{\beta_k}{\sigma_k}\, \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_k, k)\Big),
$$
:eqlabel:`eq_diffusion-mu-theta`

而两个均值之差是噪声误差的一个倍数：

$$
\begin{aligned}
L_{k-1} &= \mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}\Big[\frac{\beta_k^2}{2\nu_k (1 - \beta_k)\sigma_k^2}\, \big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon, k)\big\|^2\Big] \\
&\quad + \textrm{const}.
\end{aligned}
$$
:eqlabel:`eq_diffusion-lt-eps`

该界的每一项都是 :numref:`sec_diffusion-gaussian-paths` 中某一噪声水平上的噪声回归，带有一个权重；当 $\nu_k = \tilde\beta_k$ 时，该权重为 $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$。在第 $k$ 步中，信噪比 $\alpha_k^2/\sigma_k^2$ 以因子 $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$ 下降，因此令 $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$，权重为

$$
\frac{\beta_k}{2(1 - \beta_k)\sigma_{k-1}^2} = \tfrac12\big(e^{\lambda_{k-1} - \lambda_k} - 1\big) \approx \tfrac12(\lambda_{k-1} - \lambda_k).
$$

该界按照每一步降低对数信噪比的幅度来收费。下面的单元打印出我们的 VP 链（$T = 1000$）上的两个权重，并与对数信噪比步长的一半并列。

```{.python .input #design-space-from-the-bound-to-weighted-regression}
%%tab pytorch, jax
vp = d2l.GaussianPath.vp()
a, s = vp.grid(1000)
a, s = [float(v) for v in a[::-1]], [float(v) for v in s[::-1]]  # k = 0..T
for k in (2, 10, 100, 500, 1000):
    beta = 1 - (a[k] / a[k - 1]) ** 2
    beta_tilde = beta * s[k - 1] ** 2 / s[k] ** 2
    weight = lambda nu: beta ** 2 / (2 * nu * (1 - beta) * s[k] ** 2)
    dlam = math.log((a[k - 1] * s[k]) ** 2 / (a[k] * s[k - 1]) ** 2)
    print(f'k = {k:4d}: weight {weight(beta):.4f} (nu = beta), '
          f'{weight(beta_tilde):.4f} (nu = beta_tilde), '
          f'half log-SNR step {dlam / 2:.4f}')
```

在步长较小之处，$\nu_k = \tilde\beta_k$ 的权重等于对数信噪比步长的一半，而 $\nu_k = \beta_k$ 的权重仅在起始处与之不同。两者都在最初几步最大，那里对数信噪比下降最快：所打印的半步长的两倍在 $k = 2$ 处为 $0.78$，在 $k = 10$ 处为 $0.157$。任何等时间步长的网格都无法避免这一点。即便是常数 $\beta$，在第 $k$ 步也至少使对数信噪比下降 $\log(k/(k-1))$，在 $k = 2$ 处为 $\log 2 \approx 0.69$，在 $k = 10$ 处为 $\log(10/9) \approx 0.105$；而我们的 $\beta$ 沿链增长，最初几步下降得更多。最初的几十步之后，两个权重都维持在 $0.01$ 附近或更低。:numref:`sec_diffusion-gaussian-paths` 中的简单损失，

$$
L_{\textrm{simple}}(\boldsymbol\theta) = \mathbb{E}_{k,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon, k)\big\|^2,
$$

其中 $k$ 在 $\{1, \ldots, T\}$ 上均匀分布，把所有权重都设为一，因此相对于该界而言忽略了噪声最小的那些步骤。:citet:`ho2020denoising` 却发现它反而给出更好的样本。这些步骤承载着图像最精细的细节（:numref:`subsec_diffusion-design-space-scales`），似然会将其完全计入，而观察者几乎注意不到。

随着步长缩小，加权和变成对数信噪比上的积分，

$$
L(\mathbf{x}_0) \to \frac12 \int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}_{\boldsymbol\epsilon}\big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda)\big\|^2\, d\lambda + L_T + L_0,
$$
:eqlabel:`eq_diffusion-elbo-continuous`

其中 $\mathbf{x}_\lambda$ 是路径上对数信噪比为 $\lambda$ 的点 :cite:`Kingma.Salimans.Poole.ea.2021`，从最小噪声水平处的 $\lambda_{\max}$ 到路径末端的 $\lambda_{\min}$。换言之，该界就是噪声误差以权重一在对数信噪比上的积分，再加上两个端点项。取极限要求步长在 $\lambda$ 上很小，而链的网格在数据端恰恰缺乏这一点：无论 $T$ 多大，从第一步到第二步对数信噪比的下降都超过 $\log 2$。在那里链的界是松的（习题 :exref:`ex_design-space-weights-of-the-bound`）。

### 混合分布的一个数值

有两个数值可以衡量一个习得网络的似然。边界 :eqref:`eq_diffusion-elbo-continuous` 属于随机反向过程。:numref:`sec_diffusion-integration` 中的概率流 ODE 是从噪声到数据的确定性映射，其密度由变量变换得出。对于精确的流场，两者一致；对于习得的网络则未必。我们在 VP 路径上用 :numref:`sec_diffusion-gaussian-paths` 中混合分布的配方训练一个噪声预测器，共 $20{,}000$ 步。

```{.python .input #design-space-a-number-for-the-mixture}
%%tab pytorch
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)

torch.manual_seed(0)
_, ema, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(vp, 'eps'),
    lambda: mix.sample(512), 20_000, cosine=True, ema_half_life=700)
```

```{.python .input #design-space-a-number-for-the-mixture}
%%tab jax
mix = d2l.GaussianMixture.three_modes()

_, ema, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(0)), d2l.regression_loss(vp, 'eps'),
    lambda key: mix.sample(key, 512), 20_000, jax.random.key(0),
    cosine=True, ema_half_life=700)
```

沿 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 的一条轨迹，对数密度以 $-\nabla \cdot \mathbf{u}_t$ 的速率变化：流把点拉开的地方，密度会变稀。这正是 :numref:`sec_mdl-continuous-normalizing-flows` 中的瞬时变量变换。从很小时刻 $t_{\min}$ 的一个数据点积分到 $t = 1$（那里密度是标准高斯），得到

$$
\log p(\mathbf{x}_{t_{\min}}) = \log \mathcal{N}(\mathbf{x}_1; \mathbf{0}, \mathbf{I}) + \int_{t_{\min}}^{1} \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\, dt.
$$

`pf_nll` 在 100 个步长上把点及其累积散度一起积分，这些步长向数据端聚集，因为那里流场变化最快。它采用经典的四阶 Runge--Kutta 方法（:numref:`sec_mdl-euler-runge-kutta`），这是 :numref:`sec_diffusion-samplers` 中 Heun 方法的近亲，每步对场求值四次。速度通过 :numref:`sec_diffusion-gaussian-paths` 中的转换由噪声预测得到。散度是 $2 \times 2$ 雅可比矩阵的迹，每个坐标一次前向模式求导；在 $d$ 维中每次求值需要 $d$ 次求导，这就是为什么图像需要更便宜的估计（习题 :exref:`ex_design-space-hutchinson`）。我们从 $t_{\min} = 0.001$ 开始，那里噪声约为信号的 $1\%$，并以混合分布的精确噪声预测作为参考。

```{.python .input #design-space-a-number-for-the-mixture-1}
%%tab pytorch
def eps_exact(x, t):
    """E[eps | x_t] of the mixture, from its posterior mean."""
    x0 = mix.posterior_mean(x, vp.alpha(t), vp.sigma(t))
    return vp.x0_eps('x0', x0, x, t)[1]

def pf_nll(eps_fn, path, x, t_min=1e-3, steps=100):
    """-log p(x) under the probability-flow ODE, RK4 from t_min to 1."""
    def f(x, t):                              # velocity and its divergence
        t = torch.full((len(x),), t, device=x.device)
        def u(x):                             # the velocity, by x0_eps, target
            x0, eps = path.x0_eps('eps', eps_fn(x, t), x, t)
            return path.target('velocity', x0, eps, t)
        e = torch.eye(x.shape[1], device=x.device)
        jvps = [torch.func.jvp(u, (x,), (e_i.expand_as(x),)) for e_i in e]
        return jvps[0][0], sum(j[1][:, i] for i, j in enumerate(jvps))
    ts = (t_min + (1 - t_min) * torch.linspace(0, 1, steps + 1) ** 2).tolist()
    div = torch.zeros(len(x), device=x.device)
    for ta, tb in zip(ts[:-1], ts[1:]):       # from the data to the noise
        h = tb - ta
        k1, d1 = f(x, ta)
        k2, d2 = f(x + h / 2 * k1, ta + h / 2)
        k3, d3 = f(x + h / 2 * k2, ta + h / 2)
        k4, d4 = f(x + h * k3, tb)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        div = div + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    return (x ** 2).sum(1) / 2 + x.shape[1] / 2 * math.log(2 * math.pi) - div
```

```{.python .input #design-space-a-number-for-the-mixture-1}
%%tab jax
def eps_exact(x, t):
    """E[eps | x_t] of the mixture, from its posterior mean."""
    x0 = mix.posterior_mean(x, vp.alpha(t), vp.sigma(t))
    return vp.x0_eps('x0', x0, x, t)[1]

def pf_nll(eps_fn, path, x, t_min=1e-3, steps=100):
    """-log p(x) under the probability-flow ODE, RK4 from t_min to 1."""
    def f(x, t):                              # velocity and its divergence
        t = jnp.full((len(x),), t)
        def u(x):                             # the velocity, by x0_eps, target
            x0, eps = path.x0_eps('eps', eps_fn(x, t), x, t)
            return path.target('velocity', x0, eps, t)
        e = jnp.eye(x.shape[1])
        jvps = [jax.jvp(u, (x,), (jnp.broadcast_to(e_i, x.shape),))
                for e_i in e]
        return jvps[0][0], sum(j[1][:, i] for i, j in enumerate(jvps))
    ts = t_min + (1 - t_min) * jnp.linspace(0, 1, steps + 1) ** 2
    def step(i, carry):                       # from the data to the noise
        x, div = carry
        ta, tb = ts[i], ts[i + 1]
        h = tb - ta
        k1, d1 = f(x, ta)
        k2, d2 = f(x + h / 2 * k1, ta + h / 2)
        k3, d3 = f(x + h / 2 * k2, ta + h / 2)
        k4, d4 = f(x + h * k3, tb)
        return (x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4),
                div + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4))
    x, div = jax.lax.fori_loop(0, steps, step, (x, jnp.zeros(len(x))))
    return (x ** 2).sum(1) / 2 + x.shape[1] / 2 * math.log(2 * math.pi) - div
```

我们从 `mix` 中抽取 20,000 个测试点，并在前 4,000 个点上运行 `pf_nll`，
分别采用精确噪声预测器 `eps_exact` 和习得网络 `ema`，
把它们的概率流负对数似然与真实值
`-mix.log_prob(test)` 进行比较：

```{.python .input #design-space-a-number-for-the-mixture-2}
%%tab pytorch
torch.manual_seed(1)
test = mix.sample(20_000)
nll = -mix.log_prob(test)
mean_se = lambda v: f'{v.mean():.4f} +- {v.std() / math.sqrt(len(v)):.4f}'
with torch.no_grad():
    pf_exact, pf_net = (pf_nll(f, vp, test[:4000]) for f in (eps_exact, ema))
print(f'true NLL {mean_se(nll[:4000])} nats')
print(f'flow, exact field - true: {mean_se(pf_exact - nll[:4000])}')
print(f'flow, network - exact field: {mean_se(pf_net - pf_exact)}')
```

```{.python .input #design-space-a-number-for-the-mixture-2}
%%tab jax
k_test, k_bound = jax.random.split(jax.random.key(1))
test = mix.sample(k_test, 20_000)
nll = -mix.log_prob(test)
mean_se = lambda v: f'{v.mean():.4f} +- {v.std() / math.sqrt(len(v)):.4f}'
pf_exact, pf_net = (pf_nll(f, vp, test[:4000]) for f in (eps_exact, ema))
print(f'true NLL {mean_se(nll[:4000])} nats')
print(f'flow, exact field - true: {mean_se(pf_exact - nll[:4000])}')
print(f'flow, network - exact field: {mean_se(pf_net - pf_exact)}')
```

精确流场的流把真实的每点 2.5 nat 复现到小数点后约四位，这检验了积分器。习得网络的负对数似然与之相差仅几千分之一 nat，这个配对差异的标准误约为千分之一。网络学到的是密度本身，而不只是如何从它采样。

该界需要它的两个端点项。先验项约为 $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ nat。最后一步输出一个以 $\hat{\mathbf{x}}_0$ 为中心、方差为最小噪声水平的 $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ 的高斯分布，而由于 $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$，

$$
L_0 = \frac{d}{2} \log\big(2\pi e^{-\lambda_{\max}}\big) + \frac12\, \mathbb{E}\big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_{t_{\min}}, t_{\min})\big\|^2 .
$$

在单元打印结果之前，我们可以预测这个拆分。在二维情形、噪声水平为 $0.01$ 时，第一部分约为 $-7.3$ nat，即一个极窄高斯分布的对数归一化项。第二部分约为 $1$，是一个无法把如此小的噪声与数据自身变化区分开的网络所期望的平方误差的一半，所以 $L_0 \approx -6.3$。如果整个界接近 2.5 nat，那么积分本身必须约为 $2.5 + 6.3 \approx 8.8$ nat。两部分都不是似然；只有它们的和才给出一个界。

`bound` 用蒙特卡洛估计该积分，$\lambda$ 均匀且分层抽样。要把界确定到 $0.01$ nat 需要几百万次网络求值。当两个预测器看到相同的点、噪声水平和噪声时，比较它们的差异所需的样本少得多，因为此时大部分蒙特卡洛噪声对二者是共同的，会相互抵消（:numref:`subsec_mdl-paired-comparisons`）；因此 `bound` 在一组共享抽样上评估多个预测器。

```{.python .input #design-space-a-number-for-the-mixture-3}
%%tab pytorch
@torch.no_grad()
def bound(eps_fns, path, x0, draws, t_min=1e-3):
    """Per-point bound on -log p(x0) for each eps(x, t), on shared draws,
    and its integral over the log-SNR alone."""
    n, d = x0.shape
    a1, s1 = (f(torch.tensor(1.0)).item() for f in (path.alpha, path.sigma))
    lam_max = path.log_snr(torch.tensor(t_min)).item()
    lam_min = 2 * math.log(a1 / s1)               # the end of the path
    scale = (lam_max - lam_min) / (2 * draws)
    prior = (((a1 * x0) ** 2).sum(1) / 2         # KL to N(0, I)
             + d / 2 * (s1 ** 2 - 1 - 2 * math.log(s1)))
    t = torch.full((n,), t_min, device=x0.device)
    eps = torch.randn_like(x0)
    x = path.sample(x0, t, eps)               # the reconstruction term
    ends = [prior + d / 2 * math.log(2 * math.pi / math.exp(lam_max))
            + ((f(x, t) - eps) ** 2).sum(1) / 2 for f in eps_fns]
    integrals = [torch.zeros(n, device=x0.device) for _ in eps_fns]
    for _ in range(draws):                    # log-SNR uniform, stratified
        u = (torch.randperm(n, device=x0.device)
             + torch.rand(n, device=x0.device)) / n
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = torch.randn_like(x0)
        x = path.sample(x0, t, eps)
        for i, f in enumerate(eps_fns):
            integrals[i] += scale * ((f(x, t) - eps) ** 2).sum(1)
    return [e + i for e, i in zip(ends, integrals)], integrals

(b_exact, b_net), (integral, _) = bound([eps_exact, ema], vp, test, 64)
print(f'exact field: integral {integral.mean():.2f} nats, '
      f'prior and reconstruction {(b_exact - integral).mean():.2f} nats')
print(f'bound, exact field - true: {mean_se(b_exact - nll)}')
print(f'bound, network - exact field: {mean_se(b_net - b_exact)}')
```

```{.python .input #design-space-a-number-for-the-mixture-3}
%%tab jax
def bound(eps_fns, path, x0, draws, key, t_min=1e-3):
    """Per-point bound on -log p(x0) for each eps(x, t), on shared draws,
    and its integral over the log-SNR alone."""
    n, d = x0.shape
    a1, s1 = (float(f(jnp.array(1.0))) for f in (path.alpha, path.sigma))
    lam_max = float(path.log_snr(jnp.array(t_min)))
    lam_min = 2 * math.log(a1 / s1)               # the end of the path
    scale = (lam_max - lam_min) / (2 * draws)
    prior = (((a1 * x0) ** 2).sum(1) / 2         # KL to N(0, I)
             + d / 2 * (s1 ** 2 - 1 - 2 * math.log(s1)))
    key, k_eps = jax.random.split(key)
    t, eps = jnp.full((n,), t_min), jax.random.normal(k_eps, x0.shape)
    x = path.sample(x0, t, eps)               # the reconstruction term
    ends = [prior + d / 2 * math.log(2 * math.pi / math.exp(lam_max))
            + ((f(x, t) - eps) ** 2).sum(1) / 2 for f in eps_fns]
    integrals = [jnp.zeros(n) for _ in eps_fns]
    for k in jax.random.split(key, draws):    # log-SNR uniform, stratified
        k_perm, k_u, k_eps = jax.random.split(k, 3)
        u = (jax.random.permutation(k_perm, n)
             + jax.random.uniform(k_u, (n,))) / n
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = jax.random.normal(k_eps, x0.shape)
        x = path.sample(x0, t, eps)
        integrals = [o + scale * ((f(x, t) - eps) ** 2).sum(1)
                     for o, f in zip(integrals, eps_fns)]
    return [e + i for e, i in zip(ends, integrals)], integrals

(b_exact, b_net), (integral, _) = bound([eps_exact, ema], vp, test, 64,
                                        k_bound)
print(f'exact field: integral {integral.mean():.2f} nats, '
      f'prior and reconstruction {(b_exact - integral).mean():.2f} nats')
print(f'bound, exact field - true: {mean_se(b_exact - nll)}')
print(f'bound, network - exact field: {mean_se(b_net - b_exact)}')
```

单元证实了预测：积分约为 8.75 nat，端点项约为 $-6.3$。对精确流场而言，在全部 20,000 个测试点上逐点配对后，该界减去真实负对数似然在其 $0.015$ 的标准误内为零，因此使用最优预测器时，连续界在该精度下没有间隙。网络的界比精确流场的界高约 0.005 nat，这一配对差异可分辨至 0.0005 nat。两种度量一致：在这个混合分布上，该网络与最大似然相差不到 0.005 nat。

### 简单损失与界的对比

这个结果尚未回答开头的问题。当容量富余时，任何覆盖所有噪声水平的加权都有相同的最小化点——精确的噪声预测，因此它们都会得到同样接近的结果。只有当网络太小、无法在所有地方都精确时，加权才会起作用；此时它决定了误差落在何处。于是我们用两种加权训练噪声预测器：简单损失和界自身的加权（$\lambda$ 均匀，`bound_loss` 通过 `time_at` 抽取），分别采用完整宽度和 32 个隐藏单元，每种配置两个随机种子。八个模型各训练 10,000 步，即上面模型预算的一半，以控制实验开销。在看到结果之前我们可以先猜一下。完整宽度下两种加权应基本一致。32 个单元时，按界加权的模型应有更低的界，因为这正是它的训练目标。简单损失把远更少的抽样用于近乎干净的点，而把更多抽样用于噪声水平高的点——每个样本和每条流轨迹都会经过这些点——因此它可能在那里表现得更好。

```{.python .input #design-space-a-number-for-the-mixture-4}
%%tab pytorch
def bound_loss(path, t_min=1e-3):
    """The noise regression with the log-SNR uniform: the bound's weighting."""
    lam_max, lam_min = (path.log_snr(torch.tensor(t)).item()
                        for t in (t_min, 1.0))
    def loss_fn(net, x0):
        u = torch.rand(len(x0), device=x0.device)
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = torch.randn_like(x0)
        return ((net(path.sample(x0, t, eps), t) - eps) ** 2).sum(1).mean()
    return loss_fn

losses = {'simple': d2l.regression_loss(vp, 'eps'), 'bound': bound_loss(vp)}
nets = {}
for width in (256, 32):
    for name, loss_fn in losses.items():
        for seed in (0, 1):
            torch.manual_seed(seed)
            nets[width, name, seed] = d2l.train_regression(
                d2l.TimeMLP(width, 3).to(device), loss_fn,
                lambda: mix.sample(512), 10_000, cosine=True,
                ema_half_life=700)[1]
```

```{.python .input #design-space-a-number-for-the-mixture-4}
%%tab jax
def bound_loss(path, t_min=1e-3):
    """The noise regression with the log-SNR uniform: the bound's weighting."""
    lam_max, lam_min = (float(path.log_snr(jnp.array(t)))
                        for t in (t_min, 1.0))
    def loss_fn(net, x0, key):
        k_u, k_eps = jax.random.split(key)
        u = jax.random.uniform(k_u, (len(x0),))
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = jax.random.normal(k_eps, x0.shape)
        return ((net(path.sample(x0, t, eps), t) - eps) ** 2).sum(1).mean()
    return loss_fn

losses = {'simple': d2l.regression_loss(vp, 'eps'), 'bound': bound_loss(vp)}
nets = {}
for width in (256, 32):
    for name, loss_fn in losses.items():
        for seed in (0, 1):
            nets[width, name, seed] = d2l.train_regression(
                d2l.TimeMLP(width, 3, rngs=nnx.Rngs(seed)), loss_fn,
                lambda key: mix.sample(key, 512), 10_000,
                jax.random.key(seed), cosine=True, ema_half_life=700)[1]
```

每个模型由三种方式评估：界、流似然（两者都作为在测试点上相对精确流场的配对差异），以及从共享噪声经祖先链抽取并在真实密度下打分的样本。对于样本，我们报告其在真实密度下的平均负对数似然，以及离群点的比例——即距离每个模式都超过三个标准差的点的比例；数据本身约为 2.47 nat 和 1%。

```{.python .input #design-space-a-number-for-the-mixture-5}
%%tab pytorch
b_all, _ = bound([eps_exact, *nets.values()], vp, test, 64)
torch.manual_seed(2)
z = torch.randn(20_000, 2, device=device)        # shared by every model
rows = {}
for (width, name, _), net, b_net in zip(nets, nets.values(), b_all[1:]):
    with torch.no_grad():
        flow = pf_nll(net, vp, test[:4000])
        torch.manual_seed(3)  # the same injected noise for every model
        x = d2l.ancestral_sample(d2l.make_pred(net, vp, 'eps'), z, vp, 1000)
    rows.setdefault((width, name), []).append(
        ((b_net - b_all[0]).mean(), (flow - pf_exact).mean(), mix.nll(x),
         mix.summary(x)['stray']))
print('width loss    bound - exact  flow - exact  samples: NLL  strays'
      '   (seeds 0, 1)')
for (width, name), (r0, r1) in rows.items():
    print(f'{width:5} {name:7}' + ''.join(
        f'{v0:7.4f}{v1:7.4f}' if i < 2 else f'{v0:7.3f}{v1:7.3f}'
        for i, (v0, v1) in enumerate(zip(r0, r1))))
print(f'data {"":36}{mix.nll(test):7.3f}{mix.summary(test)["stray"]:14.3f}')
```

```{.python .input #design-space-a-number-for-the-mixture-5}
%%tab jax
b_all, _ = bound([eps_exact, *nets.values()], vp, test, 64, k_bound)
z = jax.random.normal(jax.random.key(2), (20_000, 2))  # shared by every model
rows = {}
for (width, name, _), net, b_net in zip(nets, nets.values(), b_all[1:]):
    flow = pf_nll(net, vp, test[:4000])
    x = d2l.ancestral_sample(d2l.make_pred(net, vp, 'eps'), z, vp, 1000,
                             jax.random.key(3))
    rows.setdefault((width, name), []).append(
        ((b_net - b_all[0]).mean(), (flow - pf_exact).mean(), mix.nll(x),
         mix.summary(x)['stray']))
print('width loss    bound - exact  flow - exact  samples: NLL  strays'
      '   (seeds 0, 1)')
for (width, name), (r0, r1) in rows.items():
    print(f'{width:5} {name:7}' + ''.join(
        f'{v0:7.4f}{v1:7.4f}' if i < 2 else f'{v0:7.3f}{v1:7.3f}'
        for i, (v0, v1) in enumerate(zip(r0, r1))))
print(f'data {"":36}{mix.nll(test):7.3f}{mix.summary(test)["stray"]:14.3f}')
```

完整宽度下加权影响很小。四个模型在两种度量上都与精确流场相差不到 0.02 nat，样本也无法区分，离群点比例接近数据的水平。不过每种加权在自己的度量上已经领先：界上领先 0.001–0.005 nat，流上领先 0.005–0.01 nat。32 个单元时差距扩大，并延伸到样本上。按界加权的模型拥有更低的界，低 0.01–0.02 nat。简单损失虽然并不是似然的界，却给出更好的流似然——其负对数似然低 0.01–0.02——以及更好的样本：样本负对数似然低 0.02–0.06，离群点更少，约 1.5%–1.8%，而另一种是 2.0%–2.3%。在这个混合分布上，按界训练并没有让小网络获得最佳的似然。可能的原因正如我们此前猜测的抽样去向：$\lambda$ 在 $[-10.05, 9.12]$ 上均匀分布，使界约有 $7/19$（超过三分之一）的抽样落在 $\lambda = 2$ 以上，那里点几乎干净；而我们的 VP 路径上均匀的 $t$ 只有约十分之一落在那里。

因此，对开头问题的回答是否定的，但有一个附带条件。简单损失并非似然界，而是该界的被积函数在另一种权重下的形式。容量富余时，权重至多让两种似然各变动约 0.01 nat；容量不足时，它决定了是得到一侧更好的界，还是另一侧更好的流似然与更好的样本。

## 作为加权的各项目标

界对数信噪比的每个单位赋予相同权重，简单损失对链的每一步赋予相同权重，而流匹配在另一条路径上回归速度。用一个公共变量来看，它们是同一个目标的三种加权。

### 对数信噪比形式

我们的每种损失都会抽取一个时刻 $t$、构造 $\mathbf{x}_t$，并取某个目标的平方误差。在固定的 $\mathbf{x}_t$ 下，每个目标关于噪声预测都是仿射的，其标量斜率只依赖于 $t$，因此每个平方误差都是 $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$，其中因子 $c(t)$ 由目标和路径决定。把变量从 $t$ 换成 $\lambda$，就得到 :citet:`Kingma.Gao.2023` 的形式，

$$
\begin{aligned}
\mathcal{L}_w &= \frac12 \int_{\lambda_{\min}}^{\lambda_{\max}} w(\lambda)\, \mathbb{E}\big\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\big\|^2\, d\lambda, \\
w(\lambda) &= 2\, c(t)\, p(t) \left|\frac{dt}{d\lambda}\right|,
\end{aligned}
$$
:eqlabel:`eq_diffusion-weighted-loss`

其中 $p(t)$ 是训练时刻的密度。于是一个损失可由一个函数完全描述：它在每个对数信噪比上有多在意噪声误差。界 :eqref:`eq_diffusion-elbo-continuous` 就是加权 $w \equiv 1$。

积分内的期望与路径无关：在相同的 $\lambda$ 下，两条路径上的含噪点只差一个缩放（:numref:`sec_diffusion-gaussian-paths`），因此网络面对的是同一个预测问题。于是噪声调度只能通过加权和端点 $\lambda_{\min}$、$\lambda_{\max}$ 进入 $\mathcal{L}_w$；对于界而言，端点相同的调度给出相同的损失 :cite:`Kingma.Salimans.Poole.ea.2021`。

作为最小的可手算例子，取线性路径上 $t$ 均匀的噪声损失，$c = p = 1$。那里 $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$，于是 $t = 1/(1 + e^{\lambda/2})$ 且 $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$。加权 $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ 是一个以 $\lambda = 0$ 为中心的鼓包——那里信号与噪声强度相等——两侧按 $e^{-|\lambda|/2}$ 衰减。

### 已发表目标的加权

其他目标需要两次转换。在 VP 路径上，:citet:`Salimans.Ho.2022` 的 $\mathbf{v}$ 目标满足 $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$，因此 $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$。线性路径上的速度满足同样的关系，且那里 $1/\alpha_t = 1 + e^{-\lambda/2}$。在 $t$ 均匀时得到以下加权，每个都差一个常数因子（习题 :exref:`ex_design-space-implied-weighting` 要求推导它们）。EDM 那一行自行抽取噪声水平，使用数据的尺度 $\sigma_{\mathrm{data}}$，其定义见下文 EDM 部分。

| 目标 | 路径与噪声水平 | $w(\lambda)$ |
|---|---|---|
| 界（ELBO） | 任意路径 | $1$ |
| 噪声，DDPM | VP、线性 $\beta$、$t$ 均匀 | $\lvert dt/d\lambda\rvert$ |
| 噪声 | 线性、$t$ 均匀 | $\operatorname{sech}^2(\lambda/4)$，在 $\lambda = 0$ 处成峰 |
| 噪声 | 余弦、$t$ 均匀 | $\operatorname{sech}(\lambda/2)$ |
| $\mathbf{v}$ | 余弦、$t$ 均匀 | $e^{-\lambda/2}$ |
| 速度（流匹配） | 线性、$t$ 均匀 | $e^{-\lambda/2}$ |
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

这类代数很容易差一个因子而算错，所以让计算机来检验其中两行以及 DDPM 加权的峰值。`weighting` 不经过任何代数就计算出 $t$ 均匀时的 $w(\lambda)$：因子 $c(t)$ 是目标关于预测噪声的斜率的平方，由 `x0_eps` 和 `target` 在固定的 $\mathbf{x}_t$ 处给出，而 $d\lambda/dt$ 通过前向模式微分得到，与 `rates` 中的做法一样。

```{.python .input #design-space-weightings-of-published-objectives}
%%tab pytorch
def weighting(path, kind, lam):
    """w(lambda) = 2 c(t) |dt / dlambda| for t uniform, where c is the squared
    slope of the target in the predicted noise at a fixed x_t."""
    t = path.time_at(lam)
    x, zero, one = (torch.full((len(t), 1), v) for v in (0.0, 0.0, 1.0))
    def target(eps_hat):                       # the target that eps_hat implies
        return path.target(kind, *path.x0_eps('eps', eps_hat, x, t), t)
    c = ((target(one) - target(zero)) ** 2)[:, 0]
    dlam_dt = torch.func.jvp(path.log_snr, (t,), (torch.ones_like(t),))[1]
    return 2 * c / dlam_dt.abs()

lam = torch.linspace(-8, 8, 9)
w_u = weighting(d2l.GaussianPath.linear(), 'velocity', lam)
w_v = weighting(d2l.GaussianPath.cosine(), 'v', lam)
row = lambda name, w: print(f'{name:26}' + ''.join(f'{v:8.3f}' for v in w))
print(f'{"lambda":26}' + ''.join(f'{v:8.0f}' for v in lam.tolist()))
row('velocity, linear path', w_u.tolist())
row('  times e^(lambda / 2)', (w_u * (lam / 2).exp()).tolist())
row('v, cosine path', w_v.tolist())
row('  divided by the row above', (w_v / w_u).tolist())
fine = torch.linspace(-9, 9, 1801)
peak = fine[weighting(vp, 'eps', fine).argmax()]
print(f'noise, VP path: largest weight at lambda = {peak:.1f}')
```

```{.python .input #design-space-weightings-of-published-objectives}
%%tab jax
def weighting(path, kind, lam):
    """w(lambda) = 2 c(t) |dt / dlambda| for t uniform, where c is the squared
    slope of the target in the predicted noise at a fixed x_t."""
    t = path.time_at(lam)
    x, zero, one = (jnp.full((len(t), 1), v) for v in (0.0, 0.0, 1.0))
    def target(eps_hat):                       # the target that eps_hat implies
        return path.target(kind, *path.x0_eps('eps', eps_hat, x, t), t)
    c = ((target(one) - target(zero)) ** 2)[:, 0]
    dlam_dt = jax.jvp(path.log_snr, (t,), (jnp.ones_like(t),))[1]
    return 2 * c / jnp.abs(dlam_dt)

lam = jnp.linspace(-8, 8, 9)
w_u = weighting(d2l.GaussianPath.linear(), 'velocity', lam)
w_v = weighting(d2l.GaussianPath.cosine(), 'v', lam)
row = lambda name, w: print(f'{name:26}' + ''.join(f'{v:8.3f}' for v in w))
print(f'{"lambda":26}' + ''.join(f'{v:8.0f}' for v in lam.tolist()))
row('velocity, linear path', w_u.tolist())
row('  times e^(lambda / 2)', (w_u * jnp.exp(lam / 2)).tolist())
row('v, cosine path', w_v.tolist())
row('  divided by the row above', (w_v / w_u).tolist())
fine = jnp.linspace(-9, 9, 1801)
peak = fine[weighting(vp, 'eps', fine).argmax()]
print(f'noise, VP path: largest weight at lambda = {peak:.1f}')
```

速度加权在打印出的每一位数字上都等于 $e^{-\lambda/2}$，而 $\mathbf{v}$ 加权从 $\lambda = -8$ 到 $4$ 是同一条曲线乘以 $0.64$。这个常数在噪声端为 $0.642$，即 $2 \cdot 1.008/\pi$。我们的余弦路径来自 :citet:`Nichol.Dhariwal.2021`，$\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$，带有一个 $0.008$ 的小偏移并重新缩放到从 1 开始，因此其角度推进比 $\cos\frac{\pi t}{2}$ 略慢。这个偏移只在点近乎干净时才起作用，在那里比值下降，$\lambda = 6$ 时为 $0.62$，$\lambda = 8$ 时为 $0.53$。因此，除一个常数和那个干净端之外，余弦路径上的 $\mathbf{v}$ 预测与线性路径上的流匹配是同一个目标 :cite:`Gao.Hoogeboom.Heek.ea.2024`。VP 路径上的噪声损失在 $\lambda = -0.9$ 处达到峰值，略偏于信号与噪声相等之点的噪声一侧。:numref:`sec_diffusion-gaussian-paths` 中的速度模型与噪声模型区别在于加权，而非所学的内容（:numref:`fig_diffusion-weightings`）。

![扩散目标作为对数信噪比 $\lambda$ 上噪声误差的加权。(a) 对数刻度下的 $w(\lambda)$：界是平的，线性 $\beta$ VP 路径上的噪声损失在 $\lambda \approx -1$ 附近达到峰值，$\mathbf{v}$ 预测与流匹配共享曲线 $e^{-\lambda/2}$，而 EDM 的加权（取论文中的 $\sigma_{\mathrm{data}} = 0.5$）是一个鼓包。(b) 三条路径上 $t$ 均匀时 $\lambda$ 的密度，以及线性路径上 :citet:`Esser.Kulal.Blattmann.ea.2024` 的 logit-normal 时刻下的密度。](../img/mdl-diffusion-weightings.svg)
:label:`fig_diffusion-weightings`

这些加权中哪些是似然界？令人意外的是，不止一个。在某个水平 $\mu$ 以下为 1、以上为 0 的加权，正是数据被加噪到对数信噪比 $\mu$ 时的界 :eqref:`eq_diffusion-elbo-continuous`：这样的数据从 $\mu$ 处开始路径，因此其界中只剩下 $\mu$ 以下的水平。关于 $\lambda$ 单调下降的加权是这类阶梯的正混合。因此这样的 $\mathcal{L}_w$ 就是数据经随机水平高斯噪声增广后的界 :cite:`Kingma.Gao.2023`。对于 $w = e^{-\lambda/2}$，混合密度 $-w'(\mu) = \tfrac12 e^{-\mu/2}$ 随对数信噪比降低而增大，所以 $\mathbf{v}$ 预测和流匹配相当于对加噪到随机水平（大多是较大的噪声）的数据做似然训练。它们训练的是能在重噪声下存活的粗结构，而给最精细的细节——它在似然中占主导——很小的权重。DDPM 的噪声损失和 EDM 的加权都呈峰值，根本不是这类界。

### 作为重要性采样的时间分布

训练时刻只通过乘积 $w(\lambda) = 2c\, p\, |dt/d\lambda|$ 进入 :eqref:`eq_diffusion-weighted-loss`。原则上，训练时刻的密度与加权是彼此独立的选择：对于从覆盖整个范围的任意密度 $p(\lambda)$ 抽取的 $\lambda$，

$$
\mathcal{L}_w = \mathbb{E}_{\lambda \sim p}\Big[\frac{w(\lambda)}{2\, p(\lambda)}\, \mathbb{E}\big\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\big\|^2\Big],
$$

即 :numref:`sec_mdl-bayes-importance` 中的重要性采样恒等式，因此 $p(\lambda)$ 只改变估计的方差。但这一选择仍然重要。线性 $\beta$ VP 路径上均匀的 $t$ 把近一半的抽样花在 $\lambda = -3$ 以下（:numref:`fig_diffusion-weightings` 的 (b) 面板），那里界的被积函数很小：$\mathbf{x}_t$ 几乎就是噪声本身，从中预测噪声很容易。:citet:`Nichol.Dhariwal.2021` 正是因此改用余弦路径。为了估计界本身，他们还按重要性抽取其步骤（习题 :exref:`ex_design-space-weights-of-the-bound`）。

实践中没有人除以 $p(\lambda)$，因此时间分布其实是一种伪装的加权。常见一种是 :citet:`Esser.Kulal.Blattmann.ea.2024` 的 *logit-normal*：$t = 1/(1 + e^{-(m + s n)})$，其中 $n \sim \mathcal{N}(0, 1)$；中心 $m$ 沿路径移动时刻，散布 $s$ 决定它们聚集的紧密程度，$m = 0$ 使它们集中在 $t = \tfrac12$ 附近。在 $m = 0$ 时不作除法直接使用，它会在路径中部附近给损失的加权乘上一个鼓包。

## 设计空间

一篇扩散模型的论文要固定一条路径、一个目标、一种加权、训练噪声水平、一个网络和一个采样器。:citet:`Karras.Aittala.Aila.ea.2022` 把这些选择拆开，并表明其中大多数都可以独立决定，这正是我们能逐项比较它们的原因。

其中一项选择——目标——在上一部分似乎消失了，因为每个目标都变成了同一个噪声误差的加权。加权的视角说明损失由哪个函数最小化，却没有说明有限网络输出该函数的难度，也没有说明把一种输出转换为另一种时误差会放大多少。因此，加权相同的两种损失可以训练出不同的网络（习题 :exref:`ex_design-space-implied-weighting` 的最后一部分寻找这一差异），网络被要求输出什么仍然重要。

### EDM 的表格

在 Karras 等人（他们把自己的方法称为 EDM）的表格列中，:numref:`tab_diffusion_models` 中的三个模型以及 EDM 自身可解读如下：

| 方法 | 训练：路径、噪声水平、加权 | 网络输出 | 采样器 |
|---|---|---|---|
| DDPM | VP、线性 $\beta$、$t$ 均匀、简单损失 | 噪声 | 祖先链，1,000 步 |
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$、$\sigma$ 的几何阶梯、权重 $\sigma^2$ | 分数 | 退火朗之万动力学 |
| 流匹配 | 线性、$t$ 均匀 | 速度 | Euler 或自适应 ODE 求解器 |
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$、权重 $1/c_{\mathrm{out}}^2$ | 预条件的干净图像 | 在 $\rho = 7$ 网格上的 Heun |

NCSN :cite:`song2019generative`（:numref:`sec_mdl-score-based-generative-modeling`）从不缩放数据（$\alpha = 1$），属于*方差爆炸*视角。EDM 在每条路径上都使用这些坐标，$\bar{\mathbf{x}} = \mathbf{x}/\alpha$，噪声水平 $\bar\sigma = \sigma/\alpha$，正如 `ode_sample` 所做的那样。

EDM 新增的一列就是这种参数化：网络输出什么，以及其输入和输出如何缩放。有两点考量决定了它。第一点是尺度。网络 $F$ 在各噪声水平间共享权重，因此它在每个水平上看到的输入和产生的输出都应具有单位方差。对于均值为零、标准差为 $\sigma_{\mathrm{data}}$ 的数据，去噪器为

$$
\begin{aligned}
D(\bar{\mathbf{x}}; \bar\sigma) &= c_{\mathrm{skip}}\, \bar{\mathbf{x}} + c_{\mathrm{out}}\, F(c_{\mathrm{in}}\, \bar{\mathbf{x}};\, \bar\sigma), \\
c_{\mathrm{in}} &= \frac{1}{\sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}}, \quad
c_{\mathrm{skip}} = \frac{\sigma_{\mathrm{data}}^2}{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}, \\
c_{\mathrm{out}} &= \frac{\bar\sigma\, \sigma_{\mathrm{data}}}{\sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}},
\end{aligned}
$$
:eqlabel:`eq_diffusion-edm-precond`

并以权重 $1/c_{\mathrm{out}}^2$ 在 $\|D - \mathbf{x}_0\|^2$ 上训练它，这也使 $F$ 的目标具有单位方差（习题 :exref:`ex_design-space-edm-preconditioning` 要求推导这些系数）。低噪声时，去噪器把输入直接透传（$c_{\mathrm{skip}} \to 1$、$c_{\mathrm{out}} \to 0$），$F$ 只作修正；高噪声时，输出是 $F$ 的猜测按数据尺度缩放的结果（$c_{\mathrm{skip}} \to 0$、$c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$）。对于未中心化的数据，推导同样成立，只需用均方根代替 $\sigma_{\mathrm{data}}$，因为其中每个方差都变成了关于零的二阶矩。Karras 等人对自然图像取 $\sigma_{\mathrm{data}} = 0.5$；我们在下面测量自己数据上的值。

尺度论证也说明了裸噪声预测器的问题所在。它通过除以信号系数把输出变成干净图像，$\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$，而在 VP 路径上 $\alpha_1 \approx 0.007$，因此在接近纯噪声处这次除法把噪声误差放大约 150 倍。噪声损失在那里只要复制输入就几乎能满足，于是没有理由把误差压到除法所需的 1/150 以下。EDM 从不除以很小的数。

第二点考量是有限网络能表示什么。图像位于一个维数远低于其像素数的集合附近，而噪声则填满每个维度。高噪声时，网络必须凭很少的信号生成整幅图像，此时干净图像是更容易的输出，那里 $c_{\mathrm{skip}} \to 0$，$F$ 预测缩放后的干净图像；低噪声时 $F$ 预测噪声的倍数，即对其输入的一个小修正。:citet:`Li.He.2026` 把这一论点推向极致：在大像素块上运行的 Transformer 无法预测噪声或速度，却能预测干净图像。

`EDM` 在路径坐标中把网络 $F(\mathbf{x}, t)$ 包进这种预条件（$c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$，其中 $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$，即便 $\alpha = 0$ 也有限）并预测干净图像；`edm_loss` 抽取对数正态的噪声水平并施加权重。Karras 等人还把噪声水平以 $\tfrac14 \log \bar\sigma$ 的形式喂给网络。本章我们的 `EDM` 与其余模型一样传入路径的时刻 $t$，这样下面的比较只改变输出。

```{.python .input #design-space-edm-s-table}
%%tab pytorch
class EDM(nn.Module):
    """Karras et al.'s preconditioned denoiser on a path; returns x0-hat."""
    def __init__(self, net, path, sigma_data=0.5):
        super().__init__()
        self.net, self.path, self.sigma_data = net, path, sigma_data

    def forward(self, x, t):
        a = self.path.alpha(t).reshape(-1, 1, 1, 1)
        s = self.path.sigma(t).reshape(-1, 1, 1, 1)
        sd = self.sigma_data
        n = torch.sqrt(s ** 2 + (a * sd) ** 2)
        return a * sd ** 2 / n ** 2 * x + s * sd / n * self.net(x / n, t)

def edm_loss(edm, x0):
    """Log-normal noise levels sigma_bar, loss weight 1 / c_out^2."""
    sigma_bar = torch.exp(-1.2 + 1.2 * torch.randn(len(x0), device=x0.device))
    t = edm.path.time_at(-2 * torch.log(sigma_bar))
    x = edm.path.sample(x0, t, torch.randn_like(x0))
    sd = edm.sigma_data
    weight = (sigma_bar ** 2 + sd ** 2) / (sigma_bar * sd) ** 2
    return (weight.reshape(-1, 1, 1, 1) * (edm(x, t) - x0) ** 2).mean()
```

```{.python .input #design-space-edm-s-table}
%%tab jax
class EDM(nnx.Module):
    """Karras et al.'s preconditioned denoiser on a path; returns x0-hat."""
    def __init__(self, net, path, sigma_data=0.5):
        self.net, self.path, self.sigma_data = net, path, sigma_data

    def __call__(self, x, t):
        a = self.path.alpha(t).reshape(-1, 1, 1, 1)
        s = self.path.sigma(t).reshape(-1, 1, 1, 1)
        sd = self.sigma_data
        n = jnp.sqrt(s ** 2 + (a * sd) ** 2)
        return a * sd ** 2 / n ** 2 * x + s * sd / n * self.net(x / n, t)

def edm_loss(edm, x0, key):
    """Log-normal noise levels sigma_bar, loss weight 1 / c_out^2."""
    k_sigma, k_eps = jax.random.split(key)
    sigma_bar = jnp.exp(-1.2 + 1.2 * jax.random.normal(k_sigma, (len(x0),)))
    t = edm.path.time_at(-2 * jnp.log(sigma_bar))
    x = edm.path.sample(x0, t, jax.random.normal(k_eps, x0.shape))
    sd = edm.sigma_data
    weight = (sigma_bar ** 2 + sd ** 2) / (sigma_bar * sd) ** 2
    return (weight.reshape(-1, 1, 1, 1) * (edm(x, t) - x0) ** 2).mean()
```

### 噪声水平与图像尺度
:label:`subsec_diffusion-design-space-scales`

一个噪声水平会从图像中抹去什么？在正交归一化的二维傅里叶变换下，标准差为 $\sigma$ 的白噪声在每个频率上都有功率 $\sigma^2$，而图像的功率集中在低频；一旦噪声功率超过图像的功率，该频率就被掩盖。下面的单元绘制测试图像的功率（在半径为每图 $r$ 个周期的环上取平均）与三个噪声水平的对比。

```{.python .input #design-space-noise-levels-are-scales}
%%tab pytorch
X, y, X_test, _ = d2l.load_fashion_mnist_pm1()
spec = torch.fft.fft2(X_test[:, 0], norm='ortho')  # noise: power sigma^2
k = torch.fft.fftfreq(28, 1 / 28, device=X.device)
ring = torch.sqrt(k[:, None] ** 2 + k ** 2).round().long().flatten()
power = (torch.bincount(ring, (spec.abs() ** 2).mean(0).flatten())
         / torch.bincount(ring))                  # the mean over each ring
r, power = torch.arange(1, 15), power[1:15].cpu()
d2l.plot(r, [power] + [torch.full((14,), s ** 2) for s in (0.1, 0.3, 1.0)],
         'cycles per image', 'power', xscale='log', yscale='log',
         legend=['images', 'noise, sigma = 0.1', 'sigma = 0.3', 'sigma = 1'])
for s in (0.1, 0.3, 0.5, 1.0, 2.0):
    hidden = (power < s ** 2).nonzero()
    print(f'sigma = {s}: noise dominates from', f'{r[hidden[0]].item()} cycles'
          if len(hidden) else 'no ring below 15')
```

```{.python .input #design-space-noise-levels-are-scales}
%%tab jax
X, y, X_test, _ = d2l.load_fashion_mnist_pm1()
spec = jnp.fft.fft2(X_test[..., 0], norm='ortho')  # noise: power sigma^2
k = jnp.fft.fftfreq(28, 1 / 28)
ring = jnp.round(jnp.sqrt(k[:, None] ** 2 + k ** 2)).astype(int).flatten()
power = (jnp.bincount(ring, (jnp.abs(spec) ** 2).mean(0).flatten())
         / jnp.bincount(ring))                    # the mean over each ring
r, power = jnp.arange(1, 15), power[1:15]
d2l.plot(r, [power] + [jnp.full((14,), s ** 2) for s in (0.1, 0.3, 1.0)],
         'cycles per image', 'power', xscale='log', yscale='log',
         legend=['images', 'noise, sigma = 0.1', 'sigma = 0.3', 'sigma = 1'])
for s in (0.1, 0.3, 0.5, 1.0, 2.0):
    hidden = jnp.nonzero(power < s ** 2)[0]
    print(f'sigma = {s}: noise dominates from', f'{int(r[hidden[0]])} cycles'
          if len(hidden) else 'no ring below 15')
```

图像功率从每图 1 个周期到 14 个周期下降了三个数量级。$\sigma = 0.1$ 的噪声在所有地方都低于它，$\sigma = 0.3$ 从约每图 9 个周期起掩盖这些环，$\sigma = 1$ 则从约 4 个周期起。因此加噪相当于一个低通滤波器，其截止频率随 $\sigma$ 增大而降低，而采样则由粗到细：高噪声步骤决定衣服的轮廓，最后几步决定其纹理 :cite:`Dieleman.2024`。

同样的视角解释了为什么调度依赖于分辨率。在 $56 \times 56$ 下若每像素噪声相同，对每个 $2 \times 2$ 块取平均即可恢复 $28 \times 28$ 的图像，而四个噪声值平均后的方差为 $\sigma^2/4$：对粗结构而言信噪比提高了四倍，于是为一个分辨率调好的调度在更高分辨率下过于容易。:citet:`Hoogeboom.Heek.Salimans.2023` 将 $\lambda_t$ 下移像素数之比的对数（习题 :exref:`ex_design-space-resolution-schedule`，:numref:`fig_diffusion-schedules`）。

![对数信噪比时钟上的噪声调度：线性 $\beta$ VP、余弦与线性路径的 $\lambda_t$ 对 $t$，以及边长变为四倍时平移后的余弦路径（$\lambda_t - \log 16$）。VP 路径终止于 $\lambda \approx -10$，其余终止于 $-\infty$。色带标出在 Fashion-MNIST 上噪声掩盖每图 6 个周期以上图像的对数信噪比。](../img/mdl-diffusion-schedules.svg)
:label:`fig_diffusion-schedules`

块平均还会放大调度末端残留的任何信号。我们的 VP 路径终止于 $\lambda \approx -10$，那里全部 784 个像素的均值的信噪比至多为 $784\, e^{-10} \approx 0.04$，远远不足以读出。Stable Diffusion 的调度在每通道 $64 \times 64$ 个值的潜变量上停止于约 $-5$ 的对数信噪比，那里一个通道的均值可达 $4096\, e^{-5} \approx 28$。模型学会了依赖幸存下来的亮度，而由于其采样器从零均值噪声开始，它无法生成很亮或很暗的图像 :cite:`Lin.Liu.Li.ea.2024`。

### 单因素比较

现在我们可以在图像上逐项检验这些选择。基准是 :numref:`sec_diffusion-images` 的配方——线性路径上 $t$ 均匀的速度预测——其余每一行只改动一处：

| 行 | 相对基准改动了什么 |
|---|---|
| `t logit-normal` | $m = 0$、$s = 1$ 的 logit-normal 时刻，即 :citet:`Esser.Kulal.Blattmann.ea.2024` 的选择 |
| `t logit-normal, m = -0.5` | 同上，中心在 $t \approx 0.38$，更靠近数据 |
| `cosine path, v` | 余弦路径上的 $\mathbf{v}$，按加权表即基准的目标 |
| `t at EDM's levels` | EDM 的对数正态噪声水平，作为下一行的对照 |
| `EDM, clean image` | EDM 预条件的干净图像，连同其噪声水平与权重 |

每个模型都是无条件的 64 通道 `d2l.UNet`，训练 5,000 次更新，即 :numref:`sec_diffusion-images` 预算的三分之一，使用两个随机种子；基准、对照以及最难解读的 EDM 使用四个种子。所有模型都用 Heun 方法从相同的 5,000 张噪声图像采样，并以 Fréchet 距离（FD）对照 5,000 张测试图像打分。采样器带来一个公平性问题。EDM 原论文在其 $\rho = 7$ 网格上采样，但 :numref:`sec_diffusion-samplers` 发现，对于用均匀时刻训练的模型，在这一预算下该网格并不优于线性网格。它仍可能适合按 EDM 噪声水平训练的模型，对照行让我们可以检验这一点。只在一个网格上比较可能偏袒某一配方，因此每个模型都在两种网格上采样：EDM 网格（49 次求值）与线性网格（48 次）。单元首先测量像素，得到 EDM 的 $\sigma_{\mathrm{data}}$，以及 :numref:`subsec_diffusion-fd-reference` 中的下限——两组真实图像之间的 FD。

```{.python .input #design-space-a-recipe-ablation}
%%tab pytorch
sigma_data = X.pow(2).mean().sqrt().item()     # root mean square of a pixel
print(f'pixels: mean {X.mean():.2f}, standard deviation {X.std():.2f}, '
      f'root mean square {sigma_data:.2f}')
cnn = d2l.fashion_feature_cnn(X, y)
f_test = d2l.fd_features(cnn, X_test[:5000])
floor = d2l.fid_score(f_test, d2l.fd_features(cnn, X_test[5000:]))
print(f'FD, real against real: {floor:.2f}')
```

```{.python .input #design-space-a-recipe-ablation}
%%tab jax
sigma_data = float(jnp.sqrt((X ** 2).mean()))  # root mean square of a pixel
print(f'pixels: mean {X.mean():.2f}, standard deviation {X.std():.2f}, '
      f'root mean square {sigma_data:.2f}')
cnn = d2l.fashion_feature_cnn(X, y)
f_test = d2l.fd_features(cnn, X_test[:5000])
floor = d2l.fid_score(f_test, d2l.fd_features(cnn, X_test[5000:]))
print(f'FD, real against real: {floor:.2f}')
```

Fashion-MNIST 大多是黑色背景：像素均值为 $-0.43$，均方根为 $0.83$，远高于论文中的 $0.5$，单元把测得的值传给 `EDM`。两组各 5,000 张的真实图像相互之间的得分略低于 $0.2$。

`logit_normal_loss` 就是把 `regression_loss` 中的均匀时刻换成 logit-normal 时刻。在线性路径上 $\bar\sigma = t/(1 - t)$，所以 $\log \bar\sigma = m + s n$：取 $m = -1.2$、$s = 1.2$ 时，速度模型正是在 EDM 的对数正态噪声水平上训练，同名那一行与 EDM 的区别仅在于参数化和权重。它也是比 $m = -0.5$ 那一行更偏向数据中心的 logit-normal，中心在 $t \approx 0.23$。

```{.python .input #design-space-a-recipe-ablation-1}
%%tab pytorch
def logit_normal_loss(path, kind, m=0.0, s=1.0):
    """regression_loss with logit-normal times t = sigmoid(m + s N(0, 1))."""
    def loss_fn(net, x0):
        t = torch.sigmoid(m + s * torch.randn(len(x0), device=x0.device))
        eps = torch.randn_like(x0)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).flatten(1).sum(1).mean()
    return loss_fn

linear, cosine = d2l.GaussianPath.linear(), d2l.GaussianPath.cosine()
unet = lambda: d2l.UNet(ch=64)
recipes = {  # name: (path, kind of prediction, network, loss)
    'base: velocity, t uniform': (linear, 'velocity', unet,
                                  d2l.regression_loss(linear, 'velocity')),
    't logit-normal': (linear, 'velocity', unet,
                       logit_normal_loss(linear, 'velocity')),
    't logit-normal, m = -0.5': (linear, 'velocity', unet,
                                 logit_normal_loss(linear, 'velocity', -0.5)),
    'cosine path, v': (cosine, 'v', unet, d2l.regression_loss(cosine, 'v')),
    "t at EDM's levels": (linear, 'velocity', unet,  # ln sigma_bar = logit t
                          logit_normal_loss(linear, 'velocity', -1.2, 1.2)),
    'EDM, clean image': (linear, 'x0',
                         lambda: EDM(unet(), linear, sigma_data), edm_loss)}
grids = {'EDM grid': d2l.edm_grid(25),            # 49 network evaluations
         'linear grid': linear.sigma_bars(25)}    # 48 network evaluations
```

```{.python .input #design-space-a-recipe-ablation-1}
%%tab jax
def logit_normal_loss(path, kind, m=0.0, s=1.0):
    """regression_loss with logit-normal times t = sigmoid(m + s N(0, 1))."""
    def loss_fn(net, x0, key):
        k_t, k_eps = jax.random.split(key)
        t = jax.nn.sigmoid(m + s * jax.random.normal(k_t, (len(x0),)))
        eps = jax.random.normal(k_eps, x0.shape)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).reshape(len(x0), -1).sum(1).mean()
    return loss_fn

linear, cosine = d2l.GaussianPath.linear(), d2l.GaussianPath.cosine()
unet = lambda seed: d2l.UNet(ch=64, rngs=nnx.Rngs(seed))
recipes = {  # name: (path, kind of prediction, network, loss)
    'base: velocity, t uniform': (linear, 'velocity', unet,
                                  d2l.regression_loss(linear, 'velocity')),
    't logit-normal': (linear, 'velocity', unet,
                       logit_normal_loss(linear, 'velocity')),
    't logit-normal, m = -0.5': (linear, 'velocity', unet,
                                 logit_normal_loss(linear, 'velocity', -0.5)),
    'cosine path, v': (cosine, 'v', unet, d2l.regression_loss(cosine, 'v')),
    "t at EDM's levels": (linear, 'velocity', unet,  # ln sigma_bar = logit t
                          logit_normal_loss(linear, 'velocity', -1.2, 1.2)),
    'EDM, clean image': (linear, 'x0',
                         lambda seed: EDM(unet(seed), linear, sigma_data),
                         edm_loss)}
grids = {'EDM grid': d2l.edm_grid(25),            # 49 network evaluations
         'linear grid': linear.sigma_bars(25)}    # 48 network evaluations
```

该循环训练每种配方，从相同的噪声出发在两种网格上对每个模型采样，并针对每一行、每个网格打印跨种子的平均 FD，随后在括号中给出每个种子的 FD。有一个结果我们在运行前就能预测。余弦路径上的 $\mathbf{v}$ 损失是基准目标在另一坐标系下的形式，因此它不应更差。

```{.python .input #design-space-a-recipe-ablation-2}
%%tab pytorch
batch_fn = lambda: X[torch.randint(0, len(X), (128,), device=X.device)]
torch.manual_seed(1)
z = torch.randn(5000, 1, 28, 28, device=device)  # the same noise for every run
four_seeds = ('base: velocity, t uniform', "t at EDM's levels",
              'EDM, clean image')         # to split EDM's gain
models, samples = {}, {}
print(f'{"FD: mean (each seed)":27} {"EDM grid":28} linear grid')
for name, (path, kind, make_net, loss_fn) in recipes.items():
    fd = {g: [] for g in grids}
    for seed in range(4 if name in four_seeds else 2):
        torch.manual_seed(seed)
        _, ema_img, _ = d2l.train_regression(make_net().to(device), loss_fn,
                                             batch_fn, 5_000)
        pred = d2l.make_pred(ema_img, path, kind)
        for g, levels in grids.items():
            x = torch.cat([d2l.heun_sample(pred, z_k, levels)
                           for z_k in z.split(1000)])
            fd[g].append(d2l.fid_score(d2l.fd_features(cnn, x), f_test))
            if seed == 0 and g == 'EDM grid':
                models[name], samples[name] = ema_img, x[:10]
    edm, lin = (f'{sum(fd[g]) / len(fd[g]):.2f} ('
                + ' '.join(f'{v:.2f}' for v in fd[g]) + ')' for g in grids)
    print(f'{name:27} {edm:28} {lin}')
```

```{.python .input #design-space-a-recipe-ablation-2}
%%tab jax
batch_fn = lambda key: X[jax.random.randint(key, (128,), 0, len(X))]
z = jax.random.normal(jax.random.key(1), (5000, 28, 28, 1))  # shared noise
four_seeds = ('base: velocity, t uniform', "t at EDM's levels",
              'EDM, clean image')         # to split EDM's gain
models, samples = {}, {}
print(f'{"FD: mean (each seed)":27} {"EDM grid":28} linear grid')
for name, (path, kind, make_net, loss_fn) in recipes.items():
    fd = {g: [] for g in grids}
    for seed in range(4 if name in four_seeds else 2):
        _, ema_img, _ = d2l.train_regression(make_net(seed), loss_fn,
                                             batch_fn, 5_000,
                                             jax.random.key(seed))
        pred = d2l.make_pred(ema_img, path, kind)
        for g, levels in grids.items():
            x = jnp.concatenate([d2l.heun_sample(pred, z[i:i + 1000], levels)
                                 for i in range(0, len(z), 1000)])
            fd[g].append(d2l.fid_score(d2l.fd_features(cnn, x), f_test))
            if seed == 0 and g == 'EDM grid':
                models[name], samples[name] = ema_img, x[:10]
    edm, lin = (f'{sum(fd[g]) / len(fd[g]):.2f} ('
                + ' '.join(f'{v:.2f}' for v in fd[g]) + ')' for g in grids)
    print(f'{name:27} {edm:28} {lin}')
```

在 5,000 次更新时（是 :numref:`sec_diffusion-latent` 中潜变量扩散将使用的 20,000 步预算的四分之一），下表在两种采样网格上、跨多个种子衡量训练早期的样本质量：

1. **采样网格敏感性：** 线性路径上训练的每个速度模型（包括按 EDM 噪声水平训练的对照）在线性网格上的 FD 比在 EDM 网格上低 $0.3$–$1.3$，而带预条件的 EDM 模型对网格选择不敏感。仅在 EDM 的噪声水平上训练本身并不会使其网格更优。
2. **训练噪声水平分布：** 相对于均匀的 $t$，把 logit-normal 训练时刻的中心放在 $m = 0$（$t = 0.5$）会使 EDM 网格上的 FD 恶化 $1.1$–$1.3$（线性网格上为 $0.5$–$0.75$）。把 logit-normal 的中心向数据端移动（$m = -0.5$，$t \approx 0.38$）或采用 EDM 的噪声水平（$m = -1.2$，$t \approx 0.23$）可消除这一劣势。
3. **目标与预条件：** 在线性网格上，基准速度配方、余弦路径上的 $\mathbf{v}$ 预测以及 EDM 在不同种子下取得相互重叠的 FD 范围。

第一个种子在 EDM 网格上的样本，按表中顺序每行一种配方，均来自相同的十张噪声图像：

```{.python .input #design-space-a-recipe-ablation-3}
%%tab pytorch
d2l.show_gray(torch.cat(list(samples.values())), len(samples), 10);
```

```{.python .input #design-space-a-recipe-ablation-3}
%%tab jax
d2l.show_gray(jnp.concatenate(list(samples.values())), len(samples), 10);
```

在大多数列中，六种配方都从相同的噪声画出同一件衣服，只在细节上不同；只有少数几列中衣服的种类发生了变化。这些配方学到几乎相同的从噪声到图像的映射，正如同一个后验均值在不同加权下所应表现的那样。

逐噪声水平的测试损失定位了居中 logit-normal 模型的劣势所在。单元在相同的 2,000 张测试图像和噪声上，评估它与基准在单个噪声水平下的表现。

```{.python .input #design-space-a-recipe-ablation-4}
%%tab pytorch
x0 = X_test[:2000]
torch.manual_seed(3)
eps = torch.randn_like(x0)
with torch.no_grad():
    for t in (0.01, 0.03, 0.1, 0.5, 0.9, 0.98):
        t = torch.full((len(x0),), t, device=device)
        x, target = linear.sample(x0, t, eps), linear.target(
            'velocity', x0, eps, t)
        loss = [((models[name](x, t) - target) ** 2).flatten(1).sum(1).mean()
                for name in ('base: velocity, t uniform', 't logit-normal')]
        print(f't = {t[0]:.2f}: loss {loss[0]:6.1f} (uniform), '
              f'{loss[1]:6.1f} (logit-normal)')
```

```{.python .input #design-space-a-recipe-ablation-4}
%%tab jax
x0 = X_test[:2000]
eps = jax.random.normal(jax.random.key(3), x0.shape)
for t in (0.01, 0.03, 0.1, 0.5, 0.9, 0.98):
    t = jnp.full((len(x0),), t)
    x, target = linear.sample(x0, t, eps), linear.target(
        'velocity', x0, eps, t)
    loss = [((models[name](x, t) - target) ** 2).reshape(len(x0), -1)
             .sum(1).mean()
             for name in ('base: velocity, t uniform', 't logit-normal')]
    print(f't = {t[0]:.2f}: loss {loss[0]:6.1f} (uniform), '
          f'{loss[1]:6.1f} (logit-normal)')
```

在 $t = \tfrac12$ 处——其大部分训练时刻都落在这里——logit-normal 模型略优于基准（损失 127 对 131）；在 $t = 0.01$ 处则差得多（约 670–700 对 420–440）。它在 $t = 0.03$ 以下每三千次训练抽样不到一次，而均匀时刻每百次就有三次；每个采样器的最后几步都用这些水平来修整精细细节。Esser 等人选择这个中心是针对大得多的图像的潜变量；按上面的尺度论证，$28 \times 28$ 的图像在更小噪声下就决定了其结构，而平移后的那一行把训练水平移到了那里。

### 选择配方

对于新模型，我们的分析给出三条设计准则：

1. **在能到达纯噪声（$\alpha_1 = 0$）的路径上选择条件良好的目标：** 线性路径上的速度预测、余弦路径上的 $\mathbf{v}$ 预测以及 EDM 预条件，在 $[0, 1]$ 的两端都保持良好的尺度；而裸噪声预测在高噪声下重构 $\hat{\mathbf{x}}_0$ 时会除以 $\alpha_t \to 0$。
2. **把训练噪声水平放在空间结构形成之处：** 对 $28 \times 28$ 图像，均匀的 $t$ 或向低噪声平移的 logit-normal（$m < 0$）优于以 $t = 0.5$ 为中心的 logit-normal；图像分辨率每提高 $r$ 倍，就把对数信噪比下移 $\log r^2$（:numref:`subsec_diffusion-design-space-scales`）。
3. **为样本选择损失加权，而非为界选择：** 加权 $w(\lambda) \equiv 1$ 训练的是似然界，并把大量精力花在低噪声的精细细节上。折损高对数信噪比的加权，例如 $w(\lambda) = e^{-\lambda/2}$（流匹配与 $\mathbf{v}$ 预测），才是实践中给出良好图像样本的加权 :cite:`Kingma.Gao.2023`。在我们的混合分布上，按界加权甚至没有让小网络获得最佳的流似然。

本章的默认配置——线性路径上 $t$ 均匀的速度回归，并在线性网格上积分——无需额外超参数即可满足这些准则。在 :numref:`sec_diffusion-latent` 中，我们将考察如何通过把扩散移入习得的潜空间，避免把网络求值花在高频像素细节上。

## 小结

反转前向加噪链定义了一个潜变量模型，其负对数似然由 ELBO 界定：ELBO 是各项噪声预测误差之和，每项以每步对数信噪比下降量的一半 $\tfrac12(\lambda_{k-1} - \lambda_k)$ 加权，其连续时间极限为 $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$。更一般地，每种标准扩散与流匹配目标都能在对数信噪比坐标下写成 $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$，其中单调递减的加权 $w(\lambda)$ 对应于噪声增广数据上的似然界；特别是线性路径上的流匹配与余弦路径上的 $\mathbf{v}$ 预测共享 $w(\lambda) \propto e^{-\lambda/2}$。在三模态混合分布上，一个习得网络在连续 ELBO 和概率流 ODE 变量变换公式两种度量下，都与精确 oracle 的负对数似然相差不到 $0.005$ nat；而在容量受限时，$w(\lambda) \equiv 1$ 给出更紧的 ELBO，未加权的噪声回归却给出更好的流似然与更少的离群样本。最后，EDM 预条件把网络输入、跳跃连接和目标在各噪声水平上都缩放到单位方差；由于白噪声对自然图像相当于低通滤波器，图像分辨率每提高 $r$ 倍，就需要把对数信噪比调度下移 $2 \log r$。

## 练习

1. [代码] **界的权重。** ● 令 $\omega_k$ 为 :eqref:`eq_diffusion-lt-eps` 中的权重。
    1. 在 VP 链的每一步 $k = 2, \ldots, 1000$ 上，分别取 $\nu_k = \beta_k$ 与 $\nu_k = \tilde\beta_k$ 计算 $\omega_k$，并在对数坐标上画出两者。对每种选择，$\sum_k \omega_k$ 中有多少比例落在 $k \le 20$ 的步骤上？简单损失在那里又占多大比例？
    1. 用精确噪声预测器、$\nu_k = \tilde\beta_k$ 以及正文中的重构项（取第 1 步的噪声水平），在混合分布上评估链的界 :eqref:`eq_diffusion-elbo-terms`。把它与真实负对数似然以及正文中的连续界比较。根据正文的两步例子，你预期哪些步骤贡献了多余部分的大部分，为什么？
    1. 链的界的小批量估计会均匀抽取 $k$。:citet:`Nichol.Dhariwal.2021` 则按概率 $p_k$ 抽取 $k$，$p_k$ 正比于 $L_{k-1}$ 逐样本值的均方根，并把抽到的项除以 $p_k$。为什么这能降低估计的方差？在混合分布上，这样的采样器最常抽取哪些步骤？
   :exlabel:`ex_design-space-weights-of-the-bound`
1. **隐含的加权。** 使用 :eqref:`eq_diffusion-weighted-loss`。
    1. 证明线性路径上 $t$ 均匀的速度损失有 $w(\lambda) \propto e^{-\lambda/2}$，并证明余弦路径 $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上的 $\mathbf{v}$ 损失具有相同的加权。
    1. 证明余弦路径上 $t$ 均匀的噪声损失有 $w(\lambda) \propto \operatorname{sech}(\lambda/2)$，并计算线性 $\beta$ VP 路径 `vp` 上噪声损失和 $\mathbf{v}$ 损失的 $w$。
    1. 这些加权中哪些关于 $\lambda$ 单调？相对于同一路径上的 $\mathbf{v}$ 损失，VP 路径上的噪声损失降低了哪些噪声水平的权重？在其最后一步降低了多少倍？
    1. （代码。）根据第一部分，余弦路径上的 $\mathbf{v}$ 损失与线性路径上的速度损失是同一个目标，然而正文的比较却用它们训练了两个不同的网络。像比较的最后一个单元那样，先用 `make_pred` 把两者的输出都转换为同一 $\lambda$ 下的噪声预测，再评估比较中两个第一种子模型在单个噪声水平下的表现。它们在哪些水平上不同？两条路径以不同尺度把同一个点喂给网络：在 $t = 1/2$ 时每条路径的输入各是什么尺度？这一差异如何解释你所看到的现象？
   :exlabel:`ex_design-space-implied-weighting`
1. [代码] **高维中的似然。** ● 在 $d$ 维中，`pf_nll` 里精确的散度每次求值需要 $d$ 次前向模式求导。用 :numref:`sec_mdl-neural-odes-cnf` 中的 Hutchinson 迹估计 $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$ 替换它，每步只用一个 Rademacher 向量 $\mathbf{r}$，只需一次求导 :cite:`Grathwohl.Chen.Bettencourt.ea.2018`。
    1. 证明所得的 $\log p$ 估计是无偏的。单次探测的方差在 :numref:`sec_mdl-neural-odes-cnf` 的习题 :exref:`ex_mdl-odes-solvers-hutchinson-variance` 第一部分中推导；测量混合分布上每点估计的标准差，并把它与习得网络和精确流场之间几千分之一 nat 的差距比较。要分辨这一差距，每步需要多少次探测，或需要多少个点？
    1. 在给 100 张测试图像的每个像素加上一个灰度级宽度（$2/255$）的均匀噪声之后，把该估计应用于比较的基准模型（线性路径上的速度）。以每维比特数 $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$ 报告结果，它计算的是 8 位图像每像素的比特数。在 256 个灰度级上均匀的密度恰好得 8 比特；一个可用的模型得分远低于此，只有几个比特或更少；接近或高于 8 的值通常意味着漏掉了 $\log 127.5$ 或出现了符号错误。15,000 次更新会带来什么变化？
   :exlabel:`ex_design-space-hutchinson`
1. **分辨率与调度。** 对每像素方差为单位值的数据，记 $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$。
    1. 证明把数据乘以常数 $\kappa$ 会使 $\mathbf{x}_t$ 中信号与噪声方差之比在每个 $t$ 上都乘以 $\kappa^2$。
    1. 把每个像素在一个 $r \times r$ 块中重复，将每幅图像上采样到 $28 r \times 28 r$ 像素，并用同一调度给大图像加噪。证明在块上平均含噪图像得到的信噪比为 $r^2\, \mathrm{SNR}_t$ 的原图像。
    1. 对 $r = 32$，即 $896 \times 896$ 的图像，计算 `vp` 的 $r^2\, \mathrm{SNR}_1$，并找出 $28 \times 28$ 路径中具有相同信噪比的时刻。对于用此调度训练、采样器从纯噪声开始的 $896 \times 896$ 模型，这一结果意味着什么？
    1. 怎样的 $\lambda_t$ 平移能让平均后的大图像经历与 $28 \times 28$ 模型相同的信噪比？把它与 :citet:`Hoogeboom.Heek.Salimans.2023` 的平移作比较。
    1. （代码。）用重复像素的方法把 Fashion-MNIST 上采样到 $56 \times 56$，在其上训练比较的基准配方两次：一次在线性路径上，一次把 $\lambda_t$ 平移 $-\log 4$，每种两个随机种子。平移带来的帮助是否超过种子间的波动，正如第四部分所预期的那样？
   :exlabel:`ex_design-space-resolution-schedule`
1. **前向后验。** 推导 :eqref:`eq_diffusion-posterior`。
    1. 写出

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

        把它写成关于 $\mathbf{x}_{k-1}$ 的两个高斯分布之积，相加其精度，并按精度比例组合其均值。
    1. 证明 $\tilde\beta_k \le \beta_k$，且仅当 $\sigma_{k-1}^2 = 1$ 时取等号。链中何处 $\tilde\beta_k$ 远小于 $\beta_k$？
    1. 在正文的两步例子中，设数据为 $\mathcal{N}(0, a^2)$。证明使界最小的方差 $\nu_2$ 是 $\mathrm{Var}(x_1 \mid x_2)$，且当 $a \to 0$ 时它等于 $\tilde\beta_2$，在 $a = 1$ 时等于 $\beta_2$，即 :citet:`ho2020denoising` 的两种选择。
   :exlabel:`ex_design-space-forward-posterior`
1. **EDM 的预条件。** ● 设 $\mathbf{x}_0$ 均值为零、每个坐标的方差为 $\sigma_{\mathrm{data}}^2$，且与噪声独立。
    1. 选择 $c_{\mathrm{in}}$ 使 $F$ 的输入 $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ 具有单位方差。把 $F$ 的训练目标写成 $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$，先选 $c_{\mathrm{skip}}$ 使其方差最小，再选 $c_{\mathrm{out}}$ 使该方差为一。用 :eqref:`eq_diffusion-edm-precond` 检验结果。对均值不为零的数据，用二阶矩代替方差重复上述过程，并证明 $\sigma_{\mathrm{data}}$ 变成均方根。
    1. 证明损失 $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ 等于 $\|F - \textrm{target}\|^2$，并证明写成噪声损失时，它是噪声误差乘以 $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$。
    1. 在 $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$ 下，证明 EDM 的加权为 $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$。它的峰值在哪里？:citet:`Kingma.Gao.2023` 通过把峰值以下所有 $\lambda$ 处的加权保持在峰值，使其变为单调。根据正文的定理，这一改变使 EDM 的目标变成了什么？
   :exlabel:`ex_design-space-edm-preconditioning`

[Discussions](https://d2l.discourse.group/t/36891)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.6]{.kicker}

似然、加权与扩散设计空间<br>**变分界（ELBO） · 对数信噪比加权 w(λ) · 概率流 ODE 似然 · EDM 预条件 · 分辨率缩放**
:::
:::

::: {.slide title="噪声回归与最大似然有何关系？"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 变分界（ELBO）：** Sohl-Dickstein 等人（2015）和 Ho 等人（2020）证明反向链是一个潜变量模型，其 NLL 由加权的噪声预测误差界定。
- **2. 概率流 ODE 似然：** Song 等人（2021）沿确定性 ODE 轨迹积分 $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$，得到精确的对数密度 $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$。
- **3. 对数信噪比加权 $w(\lambda)$：** Kingma 与 Gao（2023）证明每种扩散与流目标都归结为 $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$。
:::

::: {.col .fig .big}
@fig:ch17-diff-three-likelihood-views
:::
:::
:::

::: {.slide title="作为潜变量模型的反向链（ELBO）"}
[负对数似然的变分上界]{.kicker}

::: {.cols .vc}
::: {.col}
$$-\log p_{\boldsymbol\theta}(\mathbf{x}_0) \le \mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\!\left[-\log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] =: L(\mathbf{x}_0)$$

- **精确的詹森间隙：** 该界的间隙为 $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$，当反向链与真实的时间反转后验一致时消失。
- **丢模式的惩罚：** 对 $p(\mathbf{x}_0)$ 取平均，$\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$，对丢掉的任何模式施加沉重的惩罚。
:::

::: {.col .fig}
@fig:ch17-diff-elbo-jensen
:::
:::
:::

::: {.slide title="将 ELBO 连锁相消为逐步 KL 散度"}
[先验项、去噪项与重构项]{.kicker}

::: {.cols .vc}
::: {.col}
$$L(\mathbf{x}_0) = \underbrace{D_{\textrm{KL}}(q_T \| p_T)}_{L_T \text{ (prior)}} + \sum_{k=2}^T \underbrace{\mathbb{E}_q\big[D_{\textrm{KL}}(q_{k-1|k,0} \| p_{\boldsymbol\theta})\big]}_{L_{k-1} \text{ (denoising)}} + \underbrace{\mathbb{E}_q[-\log p_{\boldsymbol\theta}(\mathbf{x}_0|\mathbf{x}_1)]}_{L_0 \text{ (recon)}}$$

- **贝叶斯连锁相消：** 用贝叶斯法则重写 $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$，使 $k = 2, \ldots, T$ 的中间边缘概率相互抵消。
- **易处理的高斯后验：** 同时以两端 $(\mathbf{x}_0, \mathbf{x}_k)$ 为条件，使 $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ 成为精确的高斯分布，其中 $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$。
:::

::: {.col .fig}
@fig:ch17-diff-elbo-telescoping
:::
:::
:::

::: {.slide title="例题：N(0, 1) 数据上的精确两步 ELBO"}
[手工验证每一项]{.kicker}

考虑 $1\text{D}$ 标准正态数据 $x_0 \sim \mathcal{N}(0, 1)$，一条 $T = 2$ 的链满足 $\beta_1 = \beta_2 = \frac{1}{2}$（$\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$），采用最优的后验均值预测器，反向方差为 $\nu_k = \beta_k$：

$$\mathbb{E}_{x_0}[L(x_0)] = \underbrace{0.144}_{L_2 \text{ (prior)}} + \underbrace{0.203}_{L_1 \text{ (denoising)}} + \underbrace{1.072}_{L_0 \text{ (reconstruction)}} = \mathbf{1.419\text{ nats}} = \frac{1}{2}\log(2\pi e)$$

- **两步即精确：** 即便步长巨大 $\beta_k = 0.5$，其和也等于 $\mathcal{N}(0, 1)$ 的精确微分熵 $\frac{1}{2}\log(2\pi e) \approx 1.419$ nat。
- **为何这里 $\nu_2 = \beta_2 = \frac{1}{2}$ 胜过 $\nu_2 = \tilde\beta_2 = \frac{1}{3}$：** 前向后验 $q(x_1 \mid x_2, x_0)$ 知道 $x_0$（所以其条件方差为 $\tilde\beta_2 = \frac{1}{3}$），而反向步骤 $p_{\boldsymbol\theta}(x_1 \mid x_2)$ 并不知道 $x_0$——取 $\nu_2 = \tilde\beta_2$ 会低估真实的反向方差，使界膨胀到 $1.466$ nat。
:::

::: {.slide title="从高斯 KL 到对数信噪比加权回归"}
[推导连续时间 ELBO 积分]{.kicker}

::: {.cols .vc}
::: {.col}
$$L(\mathbf{x}_0) \xrightarrow{T \to \infty} \frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}_{\boldsymbol\epsilon}\big[\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda)\|^2\big]\,d\lambda + L_T + L_0$$

- **ELBO 的权重是对数信噪比下降量的一半：** 当 $\nu_k = \tilde\beta_k$ 时，每步的高斯 KL 权重化简为 $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$。
- **连续时间极限（$T \to \infty$，Kingma 等人，2021）：** 对 $\Delta\lambda_k$ 的黎曼和收敛为一个与调度无关的积分，其加权平坦，即 $w(\lambda) \equiv 1$。
:::

::: {.col .fig}
@fig:ch17-diff-elbo-logsnr-integral
:::
:::
:::

::: {.slide title="考察 VP 链上的离散 ELBO 权重"}
[为什么 DDPM 舍弃了变分权重]{.kicker}

在我们的 $T = 1{,}000$ VP 链上，对 $\nu_k = \beta_k$ 与 $\nu_k = \tilde\beta_k$ 的离散 ELBO 权重 $\omega_k$，连同 $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ 一起求值，揭示出对 $k \to 0$ 的极端偏斜：

@!design-space-from-the-bound-to-weighted-regression

- **干净数据附近（$k \le 10$）的巨大权重尖峰：** 由于 $\sigma_k^2$ 起始接近零，对数信噪比在 $k = 2$ 处下降约 $0.78$、在 $k = 10$ 处下降约 $0.16$，而 $k \ge 100$ 时约为 $0.01$–$0.02$。
- **为何 $L_{\textrm{simple}}$ 把所有权重设为 $1$：** 真正的 ELBO 把约五分之一的权重放在 1,000 步中的前 20 步（$k \le 20$），约是均匀加权给它们的份额的十倍，而这些步骤只是人眼无法察觉的低噪声像素扰动；均匀的步骤加权把容量集中在图像整体结构形成的中等噪声水平上。
:::

::: {.slide title="精确流似然与连续 ELBO"}
[以 2.47 nat 的真值衡量习得密度]{.kicker}

沿概率流 ODE $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 的任意轨迹，对数密度按瞬时变量变换公式 $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ 演化：

$$\log p_{\boldsymbol\theta}(\mathbf{x}_{t_{\min}}) = \log \mathcal{N}(\mathbf{x}_1; \mathbf{0}, \mathbf{I}) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$$

@!design-space-a-number-for-the-mixture-2

@!design-space-a-number-for-the-mixture-3

::: {.d2l-note}
**与最大似然相差不到 $0.005$ nat：** 通过 100 步 RK4 积分 `pf_nll` 并估计分层的连续 ELBO `bound`，证实我们习得的 MLP 与精确的解析混合流场相差在 **$0.002$–$0.005$ nat** 以内。
:::
:::

::: {.slide title="容量瓶颈：ELBO 加权与简单损失"}
[损失加权何时起作用？]{.kicker}

当容量充裕（`width = 256`）时，任何正的加权都能达到精确 oracle。当容量受限（`width = 32`）时，加权决定了逼近误差落在何处：

@!design-space-a-number-for-the-mixture-5

- **在 `width = 32` 时，每种加权在自己的目标上取胜：** 均匀 $\lambda$（`bound`）把 $>35\%$ 的训练抽样放在 $\lambda > 2$（近乎干净的数据）处，因而 ELBO 低 $0.01$–$0.02$ nat。
- **简单损失在流似然与样本上取胜：** 均匀 $t$（`simple`）把 $90\%$ 的抽样放在噪声输运区间（$\lambda < 2$），给出更好的精确 ODE 似然（`flow - exact`）和更少的离群样本（$1.6\%$ 对 $2.2\%$）。
:::

::: {.slide title="通过对数信噪比加权 w(λ) 统一所有目标"}
[标准积分形式（Kingma 与 Gao，2023）]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_w(\boldsymbol\theta) = \frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} w(\lambda)\,\mathbb{E}\big[\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\|^2\big]\,d\lambda, \quad w(\lambda) = 2\,c(t)\,p(t)\,\left|\frac{dt}{d\lambda}\right|$$

- **连续 ELBO（$w(\lambda) = 1$）：** 在所有尺度上平坦；在干净数据上训练似然界。
- **流匹配与余弦 $\mathbf{v}$ 预测（$w(\lambda) = e^{-\lambda/2}$）：** 单调递减；等价于噪声增广数据上的 ELBO。
- **DDPM 简单损失、线性噪声与 EDM：** 钟形鼓包，聚焦于感知上的中等信噪比结构（并非似然界）。
:::

::: {.col .fig}
@fig:ch17-diff-canonical-w-lambda
:::
:::
:::

::: {.slide title="验证流匹配与 v 预测的同一性"}
[用自动微分检验 w(λ)]{.kicker}

用前向模式自动微分数值计算 $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$ 证实，线性路径上的速度回归与余弦路径上的 $\mathbf{v}$ 预测具有完全相同的 $e^{-\lambda/2}$ 加权：

@!design-space-weightings-of-published-objectives

![](../img/mdl-diffusion-weightings.svg){.nostretch width=60%}
:::

::: {.slide title="为什么单调加权是似然界"}
[噪声增广数据的解释与时间采样]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶梯函数基：** 阶梯加权 $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ 正是数据预先损坏到对数信噪比水平 $\mu$ 时的精确连续 ELBO。
- **单调递减的 $w(\lambda)$ 是各界的混合（Kingma 与 Gao，2023）：** 任意 $w'(\lambda) \le 0$ 都可分解为 $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$——即噪声增广数据上 ELBO 的平均。
- **时间采样 $p(t)$ 作为乘子：** 抽取 $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ 会把 $w(\lambda)$ 乘上一条以 $\lambda = -2m$ 为中心的钟形曲线（在线性路径上 $\lambda = -2\operatorname{logit} t$）。
:::

::: {.col .fig .big}
@fig:ch17-diff-monotone-bounds
:::
:::
:::

::: {.slide title="EDM 设计空间与网络预条件"}
[单位方差的输入、跳跃连接与目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\boldsymbol\theta}(\bar{\mathbf{x}}; \bar\sigma) = c_{\mathrm{skip}}(\bar\sigma)\,\bar{\mathbf{x}} + c_{\mathrm{out}}(\bar\sigma)\,F_{\boldsymbol\theta}\big(c_{\mathrm{in}}(\bar\sigma)\,\bar{\mathbf{x}};\; \bar\sigma\big)$$

- **精确的单位方差归一化（Karras 等人，2022）：** 取 $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$，令 $c_{\mathrm{in}} = 1/n$、$c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$、$c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$，可在 $\bar\sigma \in [0.002, 80]$ 上把网络输入和训练目标都归一化为单位方差。
- **自适应目标插值：** 使 $F_{\boldsymbol\theta}$ 从高噪声时预测干净数据 $\mathbf{x}_0/\sigma_{\mathrm{data}}$ 平滑过渡到低噪声时预测 $-\boldsymbol\epsilon$。
:::

::: {.col .fig}
@fig:ch17-diff-edm-precond
:::
:::
:::

::: {.slide title="实现 EDM 预条件与对数正态损失"}
[把任意路径包进单位方差坐标]{.kicker}

在路径坐标 $\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 中，归一化分母 $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$ 即使 $\alpha_1 = 0$ 也严格为正：

@-design-space-edm-s-table[1-12]
:::

::: {.slide title="实现 EDM 预条件与对数正态损失（续）"}
[把任意路径包进单位方差坐标]{.kicker}

`edm_loss` 抽取对数正态的噪声水平 $\bar\sigma$，并用 $1/c_{\mathrm{out}}^2$ 对每个平方误差加权：

@design-space-edm-s-table[13-]
:::

::: {.slide title="为什么白噪声相当于空间低通滤波器" layout="tight"}
[自然图像的傅里叶功率谱]{.kicker}

在正交归一化的二维傅里叶变换（`fft2`）下，各向同性高斯噪声 $\sigma\boldsymbol\epsilon$ 在所有空间频率 $k$ 上都有平坦的期望功率 $\sigma^2$，而自然图像与衣服图像则遵循陡峭的幂律衰减：

::: {.cols .vc}
::: {.col}
- **三个数量级的谱衰减：** 在 Fashion-MNIST 上从 $k = 1$ 到每图 14 个周期，信号功率下降 $1{,}000\times$。
- **依赖频率的信噪比截止：**
  - 在 $\sigma = 1.0$ 时，噪声淹没所有 $k \ge 4$ 周期／图的频率（只剩粗略的整体轮廓）。
  - 在 $\sigma = 0.3$ 时，$k \ge 9$ 周期／图的频率被掩盖。
  - 在 $\sigma = 0.1$ 时，信号在全部 14 个频率环上都占主导。
:::

::: {.col}
@!design-space-noise-levels-are-scales
:::
:::
:::

::: {.slide title="分辨率缩放与调度端点泄漏"}
[在更高分辨率下把对数信噪比平移 2 log r]{.kicker}

由于相邻像素强相关，把图像分辨率从 $H \times W$ 提高到 $(rH) \times (rW)$ 会从根本上改变粗空间结构的有效信噪比：

::: {.cols .vc}
::: {.col}
- **块平均带来的信噪比提升（$r^2\times$）：** 对一个 $r \times r$ 像素块取平均，保留了粗结构信号，同时把独立的逐像素噪声方差除以 $r^2$——使粗结构的对数信噪比上移 $+2\log r$。
- **分辨率调度平移（Hoogeboom 等人，2023）：** 要让粗结构在同一时刻 $t$ 形成，需把调度下移 $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$（例如边长变为 $4\times$ 时平移 $-\log 16 \approx -2.77$）。
- **端点亮度泄漏（Lin 等人，2024）：** 在 $64 \times 64$ 网格上把调度停止于 $\lambda_1 = -5$，会留下通道均值 $\mathrm{SNR} = 4096\,e^{-5} \approx 28$，使零均值噪声起始的采样器无法生成很暗或很亮的图像。
:::

::: {.col .fig}
![](../img/mdl-diffusion-schedules.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Fashion-MNIST 上的受控单因素消融"}
[检验时间分布、目标与网格]{.kicker}

从我们的基准配方（线性路径速度、$t \sim U(0, 1)$、64 通道 U-Net、$5{,}000$ 次更新）出发，每一行改变一个设计维度，跨越 2–4 个训练种子，并在 EDM（$\rho = 7$）与线性网格上评估 5,000 样本的 Heun FD：

@!design-space-a-recipe-ablation-2
:::

::: {.slide title="诊断 logit-normal 的低噪声饥饿"}
[为什么居中的 logit-normal 时刻损害 28×28 的衣服]{.kicker}

为什么把 logit-normal 训练时刻的中心放在 $m = 0$（$t = 0.5$）会使 FD 恶化 $+0.5$ 至 $+1.3$，而把中心移到 $m = -0.5$（$t \approx 0.38$）或 EDM 的 $m = -1.2$（$t \approx 0.23$）却恢复了最佳质量？

::: {.cols .vc}
::: {.col}
@!design-space-a-recipe-ablation-4

- **让精细细节区间“饥饿”（$t \le 0.03$）：** 标准 logit-normal（$m = 0, s = 1$）只有 $< 1/3000$ 的训练抽样落在 $t = 0.03$ 以下（均匀 $t$ 为 $3\%$），使 $t = 0.01$ 处的测试速度损失从 **$430$ 膨胀到 $690$**。
- **分辨率依赖：** 大型 $512^2$ 潜变量模型需要 $m = 0$，因为高分辨率提升了粗结构的信噪比；小型 $28 \times 28$ 图像在更低噪声下形成结构（$m < 0$）。
:::

::: {.col .fig}
@!design-space-a-recipe-ablation-3
:::
:::
:::

::: {.slide title="选择扩散配方：三条设计准则"}
[综合我们的实证与理论发现]{.kicker}

在新的领域或分辨率上配置扩散或流匹配配方时，有三条准则支配着设计空间：

1. **在能到达纯噪声（$\alpha_1 = 0$）的路径上选择条件良好的目标：** 线性路径上的速度预测、余弦路径上的 $\mathbf{v}$ 预测以及 EDM 预条件，在 $[0, 1]$ 两端都保持良好的尺度，既避免了 $\alpha_1 \to 0$ 时的除法爆炸，也避免了亮度泄漏（$\lambda_1 > -\infty$）。
2. **把训练噪声水平放在空间结构形成之处：** 小型 $28 \times 28$ 图像需要均匀的 $t$ 或向低噪声平移的 logit-normal（$m < 0$）；边长分辨率每提高 $r$ 倍，就把对数信噪比调度下移 $2\log r$。
3. **为样本选择损失加权 $w(\lambda)$，而非为界选择：** 平坦的 $w(\lambda) \equiv 1$（`bound`）训练似然界；折损高对数信噪比的加权，例如 $w(\lambda) = e^{-\lambda/2}$（流匹配或 $\mathbf{v}$ 预测），才是实践中给出好样本的加权（Kingma 与 Gao，2023）。在混合分布上，按界加权甚至没有让小网络获得最佳的流似然。
:::

::: {.slide title="概念检查：ELBO 拆分、加权与分辨率"}
[检验你的理解]{.kicker}

检验你对扩散似然界与设计空间的掌握：

1. **为何 $L_0$ 在连续空间中可以为负：** 对二维数据（$d = 2$），最小噪声比 $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$，不可约噪声误差为 $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$，那么重构项 $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$ 是多少？
2. **识别有效的似然界：** 在线性路径上 $t \sim U(0, 1)$ 时，噪声损失有 $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$，而速度损失有 $w(\lambda) \propto e^{-\lambda/2}$。哪一个是噪声增广数据上有效的似然界，为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$（一个微分对数密度项）。加上测得的对数信噪比积分（$\approx +8.75$ nat；在该单元实际的 $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$ 处，端点项为 $\approx -6.3$ nat），总界约为 $\mathbf{+2.47\text{ nats}}$。
2. **速度损失（$w(\lambda) \propto e^{-\lambda/2}$）：** 因为 $e^{-\lambda/2}$ 关于 $\lambda$ **单调递减**，它是噪声增广数据上阶梯 ELBO 的正混合；$\operatorname{sech}^2(\lambda/4)$ 在 $\lambda = 0$ 处达到峰值。
:::
:::

::: {.slide title="概念检查：ELBO 拆分、加权与分辨率（续）"}
[检验你的理解]{.kicker}

3. **跨分辨率平移调度：** 若对数信噪比调度 $\lambda_t$ 是针对 $28 \times 28$ 图像调好的，那么对 $56 \times 56$ 和 $112 \times 112$ 图像各需把 $\lambda_t$ 平移多少个对数信噪比单位？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 下移 $\log(r^2) = 2\log r$：对 $56 \times 56$（$r = 2$），平移 **$-\log 4 \approx -1.39$**；对 $112 \times 112$（$r = 4$），平移 **$-\log 16 \approx -2.77$**。
:::
:::

::: {.slide title="小结：似然、加权与设计空间"}
[关键要点]{.kicker}

| 设计维度 | 数学形式 | 关键理论／实证结果 | 实践设计准则 |
| :--- | :--- | :--- | :--- |
| **离散与连续 ELBO** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | 每步权重为 $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$；$w(\lambda) \equiv 1$ | 在二维混合分布上与精确 NLL 的差距在 $0.005$ nat 内 |
| **概率流 ODE 的 NLL** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | 经雅可比迹得到精确对数密度（$\text{RK4}$） | 高维时使用 Hutchinson 迹估计 $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$ |
| **标准 $w(\lambda)$ 加权** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | 流匹配与余弦 $\mathbf{v}$ 共享 $w(\lambda) \propto e^{-\lambda/2}$ | 单调递减的 $w(\lambda)$ 有利于感知样本 FD |
| **EDM 预条件** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | 在 $\bar\sigma$ 上把输入与目标的方差归一化为 $1$ | 测量数据集的均方根 $\sigma_{\mathrm{data}}$（Fashion-MNIST 上为 $0.83$） |
| **分辨率调度平移** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | $r \times r$ 池化使粗信噪比提高 $r^2$ | 分辨率越高，把训练噪声水平上移 |
:::
