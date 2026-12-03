# Neural ODEs、伴随方法与连续流
:label:`sec_mdl-neural-odes-cnf`

残差块在其输入上叠加一个修正量，欧拉法的一步也是如此（:numref:`sec_mdl-euler-runge-kutta`）。如果残差网络（:numref:`sec_resnet`）是某个微分方程的数值解，那么直接把方程本身当作模型会带来什么，又要付出什么代价？

生成式建模给出了一个回答。极大似然需要模型所产出的密度。归一化流是一个可逆的网络，于是这个密度可以由换元公式得到。该公式要求在每个样本处计算网络雅可比矩阵的行列式，对一个 $32\times32$ 像素的彩色图像，这是一个有 $3072$ 行的矩阵。在连续时间里，行列式化成了迹，而迹可以用一次反向传播来估计。

*Neural ODE* :cite:`Chen.Rubanova.Bettencourt.ea.2018` 把方程本身当作模型：一个微分方程
$\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$，其
场是一个网络，其在终止时刻的解就是输出。对它做训练和计算密度，各自都归结为在状态之外再多积分一个方程。对训练而言，这是*伴随*（adjoint）方程，最优控制在 20 世纪 50 年代发展它，是为了询问轨迹的代价如何随其控制量变化 :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`。对密度而言，它是雅可比矩阵之迹的一个积分。

与残差堆叠相比，这个模型获得了一个可逆映射、一个不再属于模型一部分的步数、一个无需存储激活值的梯度，以及一个可计算的密度。每一项收获都有一个陷阱，本节对四者逐一度量：直线上的流无法交换两个点，训练出的场被绑定在它的求解器上，不存储状态算出的梯度会漂移，而廉价的迹是有噪声的。

我们经由求解器训练这样一个模型，推导伴随方程，并沿着流追踪一个密度。需要带走的结论是伴随方程和迹法则 :eqref:`eq_mdl-ode-instant-cov`——扩散模型的似然正建立其上；只想要后者的读者可以直接从 :numref:`sec_mdl-continuous-normalizing-flows` 读起。后面的内容都不依赖关于内存与漂移的那一小节。

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

下面的单元格使用 :numref:`sec_mdl-euler-runge-kutta` 中的欧拉步和 RK4 步进行训练：循环 `solve` 取其中的 $N$ 步，每步大小为 $T/N$，而负的 $T$ 会让场反向运行。稍后对伴随方法的检验使用螺旋线矩阵 $\mathbf A$、其起点 $\mathbf{x}_0$ 以及 :numref:`sec_mdl-odes-solvers` 的矩阵指数
$e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$。

```{.python .input #mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-1}
rng = np.random.default_rng()
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # spiral sink: eigenvalues -0.5 +- i
x0 = np.array([2.0, 0.0])

def expm_eig(C, s):
    """e^{Cs} via the eigendecomposition C = V diag(mu) V^{-1}."""
    mu, V = np.linalg.eig(C)
    return (V @ np.diag(np.exp(mu * s)) @ np.linalg.inv(V)).real

def euler_step(f, x, h):
    """One forward-Euler step of size h for dx/dt = f(x)."""
    return x + h * f(x)

def rk4_step(f, x, h):
    """One classical Runge-Kutta step of size h for dx/dt = f(x)."""
    k1 = f(x)
    k2 = f(x + h / 2 * k1)
    k3 = f(x + h / 2 * k2)
    k4 = f(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def solve(step, f, x, T, N):
    """N steps of size T/N from time 0 to time T; T < 0 runs the field backward."""
    for _ in range(N):
        x = step(f, x, T / N)
    return x
```

## Neural ODE
:label:`sec_mdl-neural-odes`

Neural ODE 就是残差网络把深度变成时间后的样子。

### 从残差块到连续模型

把残差块 :cite:`He.Zhang.Ren.ea.2016` 与 ODE $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ 的前向欧拉步并排放在一起：

$$
\mathbf{x}_{l+1}=\mathbf{x}_l+\mathbf{f}_{\boldsymbol\theta_l}(\mathbf{x}_l)
\qquad\textrm{and}\qquad
\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,t_n).
$$
:eqlabel:`eq_mdl-ode-resnet-euler`

取 $h=1$ 且 $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$ 时，两个更新是同一个公式。因此，一个各块权重不同的 ResNet 就是一个随时间变化的场在层时刻上的采样，并用单位步长的欧拉法积分（:numref:`fig_mdl-dyn-resnet-as-euler` 画出了所有块共享同一个场的情形）。它的视界就是它的深度：十个块把场积分到时刻 $10$。

![左：共享同一个场的残差块堆叠，每块把学到的分支加到一个恒等跳连上。右：同一组更新被读作大小为 $h=1$ 的前向欧拉步，与同一场的精确流并列，二者间存在漂移。](../img/mdl-dyn-resnet-as-euler.svg)
:label:`fig_mdl-dyn-resnet-as-euler`

要取极限，就固定视界 $T$，让所有时刻共用一个参数向量 $\boldsymbol\theta$，并让步长收缩。用层的语言说，网络越长越深，而每一层的修正量越来越小。（场仍可依赖于 $t$：网络把 $t$ 作为一个输入，这正是同一个参数向量能服务不同块的方式。）在时刻 $t_n=nh$ 处取 $N$ 步、每步大小 $h=T/N$，则

$$
\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}_{\boldsymbol\theta}(\mathbf{x}_n,t_n),
\qquad
\mathbf{x}_N\;\xrightarrow{\;N\to\infty\;}\;
\mathbf{x}(T)=\mathbf{x}_0+\int_0^T\mathbf{f}_{\boldsymbol\theta}(\mathbf{x}(t),t)\,dt .
$$
:eqlabel:`eq_mdl-ode-neural-ode`

收敛性来自 :numref:`sec_mdl-euler-runge-kutta` 中欧拉法的误差界：对在 $\mathbf{x}$ 上满足 Lipschitz 条件的光滑场，$N$ 步之后的欧拉迭代与精确解的距离在 $O(h)$ 之内。**Neural ODE** 就是这个极限对象：其输出为
$\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ 在 $\mathbf{x}(0)=\mathbf{x}_0$ 下的解 $\mathbf{x}(T)$ 的模型。参数定义场；求解器（欧拉、RK4、自适应方法）是之后才做的选择，它会改变计算出的映射、代价与误差，但不改变模型本身。

精确映射与计算出的映射可能有质的不同，而不只是精度上的差别。场 $\dot{x}=-x$ 的精确流是 $\Phi_t(x)=e^{-t}x$，对每个 $t$ 都是 $\mathbb{R}$ 上的双射。而取 $h=1$ 的一步欧拉计算 $x+1\cdot(-x)=0$，把所有输入都映到零。相比之下，只要场在 $t$ 上连续、在 $\mathbf{x}$ 上全局 Lipschitz，精确映射就是双射：从 $\mathbf{x}(T)$ 反向运行场仍是一个恰有唯一解的问题，而那个解恰好回到起点（:numref:`sec_mdl-ode-existence-uniqueness`）。

### 直线上的序保持
:label:`subsec_mdl-flow-order`

可逆性是收获，但也是一种约束。Neural ODE 至少与它所来源的残差堆叠同等表达能力吗？在实数线上并非如此，一幅图可以说明原因。在 $(t,x)$ 平面上，Lipschitz 场的轨迹永不相交。两条若要交换 $-1$ 和 $1$ 的轨迹，就必须在中途相遇（:numref:`fig_mdl-dyn-flow-order` 的面板 (a)）。

![(a) 在直线上，Lipschitz 场的轨迹永不相交（此处 $\dot x=-x$），因此时刻 $T$ 的映射保持序；虚线所示交换 $-1$ 与 $1$ 的那对轨迹需要两条解经过同一个点。(b) 残差步 $x+f(x)$（$f(x)=-2x$）一步就交换了两点：它是一个 $hL=2$ 的欧拉步，不是流。(c) 多出一个维度便移除了障碍：角度为 $\pi$ 的旋转沿不相遇的半圆把 $(x,0)$ 带到 $(-x,0)$（颜色同 (b)）。](../img/mdl-dyn-flow-order.svg)
:label:`fig_mdl-dyn-flow-order`

**命题（$\mathbb{R}$ 上的流保持序）。** *设 $f(x,t)$ 在 $t$ 上连续、在 $x$ 上全局 Lipschitz，并记 $\Phi_t(x)$ 为从时刻 $0$ 的 $x$ 出发在时刻 $t$ 的解。那么对每个 $T>0$，映射 $\Phi_T$ 是严格递增的。*

**证明。** 设 $x<y$ 并假设 $\Phi_T(x)\ge\Phi_T(y)$。函数
$g(t)=\Phi_t(y)-\Phi_t(x)$ 连续，且 $g(0)>0$、$g(T)\le0$，于是由介值定理，存在 $s\in(0,T]$ 使 $g(s)=0$：两条轨迹在时刻 $s$ 相遇于某点 $z$。现在从 $s$ 反向运行时间。两条反向轨迹 $\tau\mapsto\Phi_{s-\tau}(x)$ 与
$\tau\mapsto\Phi_{s-\tau}(y)$ 都解同一个初值问题
$\dot{w}=-f(w,s-\tau)$、$w(0)=z$，其场仍是 Lipschitz 的。由 Picard--Lindelöf 定理，该问题只有唯一解，因此两条反向轨迹重合，而在 $\tau=s$ 处这意味着 $x=y$，矛盾。
$\blacksquare$

这个证明只有一个想法：从相遇时刻出发反向应用唯一性。由此推论，$\mathbb{R}$ 上没有任何 Neural ODE 能实现 $x\mapsto-x$：这个映射把 $-1$ 送到 $1$、把 $1$ 送到 $-1$，颠倒了两者的序。

带 $f(x)=-2x$ 的残差块 $x+f(x)$ 确实能实现它，而且只需一步
（:numref:`fig_mdl-dyn-flow-order` 的面板 (b)）。该块是 $\dot{x}=-2x$ 取 $h=1$ 的欧拉步，而它的精确流 $e^{-2t}x$ 从不颠倒序。两个论断之所以相容，是因为一个 Lipschitz �数为 $L$ 的场的欧拉步 $x+hf(x)$ 在 $hL<1$ 时保证递增：对 $x>y$，

$$
\big(x+hf(x)\big)-\big(y+hf(y)\big)\;\ge\;(x-y)-hL\,(x-y)\;=\;(1-hL)(x-y),
$$

当 $hL<1$ 时它为正。这里 $hL=2$，所以这一步可以颠倒序。有限的步长不是流，命题并未约束它。

多加一个维度就能移除障碍。:numref:`sec_mdl-odes-solvers` 中的旋转场
$\dot{\mathbf{x}}=\mathbf K\mathbf{x}$，其中
$\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$，
其流为 $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$，它把平面转过角度 $s$。若运行 $\pi$ 倍快，即 $\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$，它的时刻一映射为

$$
\Phi_1=e^{\pi \mathbf K}=\cos\pi\,\mathbf{I}+\sin\pi\,\mathbf K=-\mathbf{I}.
$$

它沿半圆把 $(x,0)$ 带到 $(-x,0)$，而轨迹在平面上彼此擦肩而过却不相遇
（:numref:`fig_mdl-dyn-flow-order` 的面板 (c)）。
这样增加维度被称为*增广*（augmentation）
:cite:`Dupont.Doucet.Teh.2019`：输入 $x$ 被嵌入为 $(x,0)$，流在平面上运行，然后读出第一个坐标。流是空间的一种连续重排，而在直线上，两个点没有空间彼此穿过。

### 经由求解器训练

Neural ODE 的前向传播是一个由 $N$ 个求解器步组成的循环。直接训练它的方式是*先离散化、再求导*：把求解器写进计算图，在 $\mathbf{x}_N$ 上计算损失，再沿展开的各步反向传播。以欧拉法为求解器时，这个程序就是一个共享同一组权重的 $N$ 块 ResNet，所以普通的自动微分即可训练它。

让我们在一个刻意简单的任务上试一试：把单位圆上的 $64$ 个点带到中心在 $(1.5,0)$、半轴为 $1.2$ 与 $0.4$ 的椭圆上的对应点，这是一次拉伸加一次平移。仿射场
$\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ 的精确流在取合适的 $\mathbf{c}$ 时可无误差地完成此事，因此我们看到的任何误差都不是因为解不存在。当用足够精确的方式积分时，训练出的场仍能达到目标吗，还是只有用训练时的十步才能达到？前一种情形说明训练找到了一个流，后一种情形只得到一个十步程序。

场有一层 $32$ 个 tanh 单元的隐藏层，损失是端点处的均方误差，Adam
（:numref:`sec_mdl-adaptive-stochastic-methods`）以学习率 $0.05$ 全批运行第
$0$ 到 $400$ 次迭代，最后一百次降到 $0.005$。我们从同一组初始权重训练两次：一次穿过 $N=10$ 步、每步 $h=0.1$ 的欧拉步，一次穿过十步 RK4，后者每步评估场四次。

```{.python .input #mdl-neural-odes-training-through-the-solver-2}
angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
X0_ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)            # circle
X1_ring = np.stack([1.5 + 1.2 * np.cos(angle), 0.4 * np.sin(angle)], axis=1)
solvers = {'Euler': euler_step, 'RK4': rk4_step}
seed = int(rng.integers(2**31))                # one initialization for both solvers
```

有了源圆 `X0_ring`、目标椭圆 `X1_ring` 和共享初始化 `seed`，`train` 通过对 `solve(step, net, X, 1.0, 10)` 的 10 步反向传播来拟合两层 `tanh` 向量场 `net`，对 `solvers` 中的每个求解器各一次：

```{.python .input #odes-solvers-neural-ode-train}
#@tab pytorch
X, Y = torch.tensor(X0_ring).float(), torch.tensor(X1_ring).float()

def train(name, step, seed):
    """Fit the field through 10 steps of one solver, from the given seed."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))
    for layer in net[::2]:                     # Glorot-uniform weights, zero biases
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [300], 0.1)  # 0.005 from 300
    losses = []
    for it in range(401):
        loss = ((solve(step, net, X, 1.0, 10) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 200 == 0:
            losses.append(loss.item())
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return net

trained = {name: train(name, step, seed) for name, step in solvers.items()}
```

```{.python .input #odes-solvers-neural-ode-train}
#@tab mxnet
X, Y = mnp.array(X0_ring, dtype='float32'), mnp.array(X1_ring, dtype='float32')

def train(name, step, seed):
    """Fit the field through 10 steps of one solver, from the given seed."""
    npx.random.seed(seed)
    net = nn.HybridSequential()
    net.add(nn.Dense(32, activation='tanh'), nn.Dense(2))
    net.initialize(init.Xavier())              # Glorot-uniform weights, zero biases
    net.hybridize()
    trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': 0.05})
    losses = []
    for it in range(401):
        if it == 300:
            trainer.set_learning_rate(0.005)   # tenfold smaller for the last 100
        with autograd.record():
            loss = ((solve(step, net, X, 1.0, 10) - Y) ** 2).mean()
        loss.backward()
        trainer.step(1)
        if it % 200 == 0:
            losses.append(float(loss))
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return net

trained = {name: train(name, step, seed) for name, step in solvers.items()}
```

```{.python .input #odes-solvers-neural-ode-train}
#@tab tensorflow
X, Y = tf.constant(X0_ring, tf.float32), tf.constant(X1_ring, tf.float32)

def train(name, step, seed):
    """Fit the field through 10 steps of one solver, from the given seed."""
    tf.keras.utils.set_random_seed(seed)
    net = tf.keras.Sequential([tf.keras.layers.Dense(32, activation='tanh'),
                               tf.keras.layers.Dense(2)])  # Glorot-uniform, zero biases
    lr = tf.keras.optimizers.schedules.PiecewiseConstantDecay([299], [0.05, 0.005])
    opt = tf.keras.optimizers.Adam(learning_rate=lr)  # 0.005 from iteration 300

    @tf.function
    def train_step():
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((solve(step, net, X, 1.0, 10) - Y) ** 2)
        opt.apply_gradients(zip(tape.gradient(loss, net.trainable_variables),
                                net.trainable_variables))
        return loss

    losses = []
    for it in range(401):
        loss = train_step()
        if it % 200 == 0:
            losses.append(float(loss))
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return tf.function(net)                    # a compiled field evaluates faster

trained = {name: train(name, step, seed) for name, step in solvers.items()}
```

```{.python .input #odes-solvers-neural-ode-train}
#@tab jax
X, Y = jnp.array(X0_ring), jnp.array(X1_ring)
k1, k2 = jax.random.split(jax.random.key(seed))
glorot = jax.nn.initializers.glorot_uniform()  # Glorot-uniform weights, zero biases
params0 = {'W1': glorot(k1, (2, 32)), 'b1': jnp.zeros(32),
           'W2': glorot(k2, (32, 2)), 'b2': jnp.zeros(2)}
opt = optax.adam(optax.piecewise_constant_schedule(0.05, {300: 0.1}))

def net(params, X):
    return jnp.tanh(X @ params['W1'] + params['b1']) @ params['W2'] + params['b2']

def flow(params, step, X, T, N):
    """solve() as a fori_loop: N steps of size T/N along the field net(params)."""
    f = lambda x: net(params, x)
    return jax.lax.fori_loop(0, N, lambda n, X: step(f, X, T / N), X)

@jax.jit(static_argnames='step')
def train_step(params, opt_state, step):
    loss, grads = jax.value_and_grad(
        lambda p: ((flow(p, step, X, 1.0, 10) - Y) ** 2).mean())(params)
    updates, opt_state = opt.update(grads, opt_state)
    return optax.apply_updates(params, updates), opt_state, loss

def train(name, step):
    """Fit the field through 10 steps of one solver, from the shared params0."""
    params, opt_state, losses = params0, opt.init(params0), []
    for it in range(401):
        params, opt_state, loss = train_step(params, opt_state, step)
        if it % 200 == 0:
            losses.append(float(loss))
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return params

trained = {name: train(name, step) for name, step in solvers.items()}
```

两个损失都从一阶量降到 $10^{-5}$ 以下。以训练它们所用的损失来衡量，两个场一样好。

接下来是两个测试。第一个直接提出我们的问题：用各自的求解器、分别以 $N=100$ 和 $N=1000$ 步积分每个训练出的场（全程 $Nh=1$）。$N$ 越大，计算出的映射就越接近该场的精确时刻一流。在运行这个单元格之前，先猜一猜它会对两个端点误差做什么。第二个测试关于可逆性，即清单上的第一项收获。把用欧拉训练的场先前进 $N$ 步、再后退 $N$ 步，并度量这次往返落点与起点的距离。一个精确的流会把每个点都送回原处。

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab pytorch
dist = lambda P, Q: torch.linalg.vector_norm(P - Q, dim=1).mean().item()
print('   N   Euler-trained   RK4-trained   Euler round trip')
with torch.inference_mode():
    for N in (10, 100, 1000):
        err = [dist(solve(solvers[k], trained[k], X, 1.0, N), Y) for k in solvers]
        fwd = solve(euler_step, trained['Euler'], X, 1.0, N)
        back = solve(euler_step, trained['Euler'], fwd, -1.0, N)
        print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab mxnet
dist = lambda P, Q: float(mnp.sqrt(((P - Q) ** 2).sum(axis=1)).mean())
print('   N   Euler-trained   RK4-trained   Euler round trip')
for N in (10, 100, 1000):
    err = [dist(solve(solvers[k], trained[k], X, 1.0, N), Y) for k in solvers]
    fwd = solve(euler_step, trained['Euler'], X, 1.0, N)
    back = solve(euler_step, trained['Euler'], fwd, -1.0, N)
    print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab tensorflow
dist = lambda P, Q: float(tf.reduce_mean(tf.norm(P - Q, axis=1)))
print('   N   Euler-trained   RK4-trained   Euler round trip')
for N in (10, 100, 1000):
    err = [dist(solve(solvers[k], trained[k], X, 1.0, N), Y) for k in solvers]
    fwd = solve(euler_step, trained['Euler'], X, 1.0, N)
    back = solve(euler_step, trained['Euler'], fwd, -1.0, N)
    print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

```{.python .input #mdl-neural-odes-training-through-the-solver-1}
#@tab jax
dist = lambda P, Q: float(jnp.linalg.norm(P - Q, axis=1).mean())
print('   N   Euler-trained   RK4-trained   Euler round trip')
for N in (10, 100, 1000):
    err = [dist(flow(trained[k], solvers[k], X, 1.0, N), Y) for k in solvers]
    fwd = flow(trained['Euler'], euler_step, X, 1.0, N)
    back = flow(trained['Euler'], euler_step, fwd, -1.0, N)
    print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

先看最后一列的往返。它在 $N=10$ 时偏离起点约 $0.055$，在 $N=100$ 时约 $0.0055$，在 $N=1000$ 时约 $0.00055$：步数每多十倍，偏差就小十倍。每一对前向与反向的欧拉步都留下一个 $h^2$ 量级的残差，$N$ 对加起来是 $O(h)$，正是欧拉法的阶。把场反向运行会撤销精确的流，但它只在极限 $h\to0$ 下才撤销欧拉程序。$hL<1$ 的欧拉程序确实有逆，因为它的每一步都是双射（练习
:exref:`ex_mdl-odes-solvers-residual-logdet`）。但那个逆由隐式步组成，而非取 $-h$ 的欧拉步。

现在看端点误差。在训练的步数下，两个场都落在距目标千分之几的范围内。出人意料的是，更细的步长反而让欧拉训练的场变差：它的误差*上升*到约 $0.02$ 后便不再变化。训练拟合的是十步程序。而该场的精确时刻一流——$N=1000$ 所逼近者——落在距目标 $0.02$ 处，不到椭圆长半轴的 $2\%$：场定义的流接近但不等于它的十步程序。

RK4 训练的场在十步、百步和千步时打印出同一个误差。十步 RK4 已把如此光滑的场计算到所示位数，因此拟合程序即是拟合流，训练之后步数就是自由的了。经由粗糙求解器训练的场是一个程序；经由精确求解器训练的场是一个流。

不过，每次迭代都得付出这份精度。经由 RK4 训练每次迭代评估场四十次，并对全部四十次评估反向传播；经由欧拉训练则十次。一百步欧拉或一个二阶求解器只会改变这个计数，别的都不变。另一种做法是把求解器彻底请出训练：以闭式已知的目标做回归来拟合场，每个样本只评估一次场，这样从一 开始拟合的就是一个流。:numref:`sec_mdl-score-matching-diffusion-flow` 与
:numref:`sec_mdl-flow-matching-transport` 正是这样学习它们的场的。

## 伴随方法
:label:`sec_mdl-adjoint-method`

训练给了我们十步程序的梯度，而程序与流已被证明是不同的映射。它们的梯度也不同吗？况且当没有有限程序能计算流时，流的梯度还能算出来吗？

能，靠的是反向模式微分中已蕴含的一个想法。反向模式把损失对一层激活值的导数逐层向后传递；
:numref:`subsec_mdl-backpropagation` 把它称为节点的伴随量。伴随方法把同一个量沿时间向后传递，每个时刻有一个节点 $\mathbf{x}(t)$。它的核心对象是*伴随状态* $\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$，即损失对时刻 $t$ 状态的梯度，而它服从一个自己的线性微分方程。

### 标量情形

在给出一般表述之前，我们先把一个例子做到底，其中每个量都有闭式。取 $\dot{x}=\theta x$，$x(0)=x_0$，端点上的损失为 $\mathcal{L}=\tfrac12x(T)^2$。直接算，
$x(T)=e^{\theta T}x_0$，故 $\partial x(T)/\partial\theta=T\,x(T)$，且

$$
\frac{\partial\mathcal{L}}{\partial\theta}=x(T)\,\frac{\partial x(T)}{\partial\theta}=T\,x(T)^2 .
$$

取 $\theta=T=x_0=1$，它等于 $e^2=7.389$。

伴随方法经由另一条路得到同一个数。对时刻 $t$ 的状态施加扰动 $\delta$，到时刻 $T$ 它会增长为 $e^{\theta(T-t)}\delta$，把损失改变 $x(T)\,e^{\theta(T-t)}\delta$，故
$a(t)=e^{\theta(T-t)}x(T)$。这个伴随量解 ODE $\dot{a}=-\theta a$，从终值 $a(T)=x(T)$ 反向积分，后者正是损失 $\ell(x)=\tfrac12x^2$ 在 $x(T)$ 处的导数。参数的改变 $\delta\theta$ 在每个时刻都把速度改变 $x(t)\,\delta\theta$，因为 $\partial f/\partial\theta=x$，而伴随量把这些扰动逐一换算成损失的变化。对时间求和，

$$
\int_0^T a(t)\,\frac{\partial f}{\partial\theta}\,dt
=\int_0^T e^{\theta(T-t)}x(T)\;e^{\theta t}x_0\,dt
=\int_0^T x(T)^2\,dt
=T\,x(T)^2 .
$$
:eqlabel:`eq_mdl-ode-scalar-adjoint`

被积函数是常数：$x$ 向前增长，$a$ 正着读时按同样的因子缩小，二者的乘积保持在 $x(T)^2$
（:numref:`fig_mdl-dyn-adjoint-timeline`）。梯度就是它下面的面积。

![$\dot x=\theta x$ 在 $\theta=1$、$x_0=1$、$T=1$ 时的标量伴随：状态向前增长，伴随量从损失梯度 $a(1)=x(1)$ 向后积分，二者的乘积为常数；参数梯度是阴影面积，$Tx(T)^2=e^2$。](../img/mdl-dyn-adjoint-timeline.svg)
:label:`fig_mdl-dyn-adjoint-timeline`

### 伴随方程

一般情形保留了标量情形的形状：一个从损失梯度出发反向运行的伴随量，以及一个把伴随量对 $\partial\mathbf{f}/\partial\boldsymbol\theta$ 积分的参数梯度。

**命题（伴随方程）。** *设 $\mathbf{f}$ 在 $\mathbf{x}$ 与 $\boldsymbol\theta$ 上连续可微，$\mathbf{x}(t)$
在 $[0,T]$ 上从固定的 $\mathbf{x}(0)$ 出发解 $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$（即场 $\mathbf{f}_{\boldsymbol\theta}$，把参数写成一个自变量），并设
$\mathcal{L}=\ell(\mathbf{x}(T))$，$\ell$ 可微。那么伴随状态满足线性 ODE*

$$
\dot{\mathbf{a}}(t) = -\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right)^{\!\top}\! \mathbf{a}(t),
\qquad
\mathbf{a}(T) = \nabla \ell(\mathbf{x}(T)),
$$
:eqlabel:`eq_mdl-ode-adjoint`

*从 $T$ 反向积分，且参数梯度是积分*

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol\theta}
= \int_0^T \left(\frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\right)^{\!\top}\! \mathbf{a}(t)\, dt,
$$
:eqlabel:`eq_mdl-ode-adjoint-grad`

*其中两个偏导数都沿轨迹 $(\mathbf{x}(t),\boldsymbol\theta,t)$ 取值* :cite:`Chen.Rubanova.Bettencourt.ea.2018`。

**证明（变分法）。** 给参数施加无穷小扰动 $\delta\boldsymbol\theta$。由于 $\mathbf{f}$ 是 $C^1$ 的，解在 $\boldsymbol\theta$ 上可微，轨迹的一阶扰动 $\delta\mathbf{x}(t)$ 服从动力学的*线性化*（对 ODE 关于 $\boldsymbol\theta$ 求导并用链式法则）：

$$
\delta\dot{\mathbf{x}}
= \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta,
\qquad
\delta\mathbf{x}(0) = \mathbf{0}.
$$

用反向 ODE :eqref:`eq_mdl-ode-adjoint` 定义 $\mathbf{a}(t)$，并对配对 $\mathbf{a}^\top\delta\mathbf{x}$ 求导：

$$
\begin{aligned}
\frac{d}{dt}\left(\mathbf{a}^\top \delta\mathbf{x}\right)
&= \dot{\mathbf{a}}^\top \delta\mathbf{x} + \mathbf{a}^\top \delta\dot{\mathbf{x}} \\
&= -\mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta
= \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta .
\end{aligned}
$$

状态耦合项抵消了，而伴随 ODE 正是为此定义的。从 $0$ 到 $T$ 积分，在左端点用 $\delta\mathbf{x}(0)=\mathbf{0}$：

$$
\mathbf{a}(T)^\top \delta\mathbf{x}(T)
= \int_0^T \mathbf{a}(t)^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\, dt \;\delta\boldsymbol\theta .
$$

左边是 $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$，损失的一阶变化；右边关于
$\delta\boldsymbol\theta$ 线性，系数即 :eqref:`eq_mdl-ode-adjoint-grad`。剩下只需把 $\mathbf{a}$ 与伴随状态等同起来。取 $\delta\boldsymbol\theta=\mathbf{0}$ 并在时刻 $s$ 注入扰动 $\delta\mathbf{x}(s)$ 重跑同一论证：此时配对 $\mathbf{a}^\top\delta\mathbf{x}$ 在 $[s,T]$ 上为常数，故
$\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$，而 :eqref:`eq_mdl-ode-adjoint` 的解正是
$\partial\mathcal{L}/\partial\mathbf{x}(s)$。$\blacksquare$

反向 ODE 关于 $\mathbf{a}$ 是线性的，矩阵是转置的雅可比。它的每一步计算
$\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$，即一个向量–雅可比乘积，代价是穿过 $\mathbf{f}$ 的一次反向模式传播
（:numref:`sec_mdl-matrix-calculus-autodiff`）。同一次传播还返回
$(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$，即参数梯度的被积函数，无论参数有多少。（ReLU 场只是分段 $C^1$，命题不覆盖它，尽管自动微分仍能逐段对展开的求解器求导。tanh 或 GELU 这类光滑激活则满足假设。）

### 反向传播即离散伴随

对欧拉程序的反向传播现在可以与伴随 ODE 逐行并排对照。为了让公式简短，设场是自治的，并记其雅可比为 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$。用链式法则对程序
$\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$ 求导，记 $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$。一步的雅可比是 $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$，于是

$$
\begin{aligned}
\mathbf{a}_n &= \big(\mathbf{I}+h\mathbf J(\mathbf{x}_n)\big)^{\!\top}\mathbf{a}_{n+1},
\qquad
\mathbf{a}_N = \nabla\ell(\mathbf{x}_N), \\
\frac{\partial\mathcal{L}}{\partial\boldsymbol\theta}
&= \sum_{n=0}^{N-1}h\left(\frac{\partial\mathbf{f}}{\partial\boldsymbol\theta}(\mathbf{x}_n)\right)^{\!\top}\mathbf{a}_{n+1}.
\end{aligned}
$$
:eqlabel:`eq_mdl-ode-discrete-adjoint`

把它与伴随 ODE :eqref:`eq_mdl-ode-adjoint` 从 $t_{n+1}$ 退回 $t_n$ 的一步显式欧拉步比较：

$$
\mathbf{a}_n=\mathbf{a}_{n+1}+h\,\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}.
$$

这两个更新只在雅可比取值的位置上不同：是在前向步的起点 $\mathbf{x}_n$，还是其终点 $\mathbf{x}_{n+1}$。
:eqref:`eq_mdl-ode-discrete-adjoint` 中的和是积分 :eqref:`eq_mdl-ode-adjoint-grad` 的矩形法则。所以，穿过求解器的反向传播是一个*离散伴随*，而施加在伴随 ODE 上的求解器是被离散化的*连续伴随*。文献把这两条路分别称为先离散再优化——也就是我们训练运行中的“先离散化、再求导”——与先优化再离散化 :cite:`Kidger.2022`。前者是程序的精确梯度，后者近似流的梯度，对欧拉法而言这两个梯度在 $h$ 的一阶上不同。本小节中值得记住的就是这一句话。

标量例子把两个梯度一起展示了。对 $\dot{x}=\theta x$，欧拉程序是 $x_N=(1+h\theta)^Nx_0$，故
$\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$，而离散伴随给出
$\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$。取
$\theta=T=x_0=1$，在 $N=10$ 时它是 $6.116$，$N=100$ 时 $7.244$，$N=1000$ 时 $7.374$，
对照精确值 $e^2=7.389$。差值 $1.27$、$0.145$ 与 $0.0148$ 随 $N$ 每翻十倍缩小十倍。

:numref:`sec_mdl-odes-solvers` 的螺旋场 $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$，其中 $\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$，
在二维中以每个成分都有闭式的方式给出同样的检验。对线性场，雅可比在每个点都是 $\mathbf A$，于是上面两条递推是同一个东西。剩下要度量的，是二者相对流的误差，此时状态、伴随量与和都是欧拉法的。

取 $\boldsymbol\theta$ 为 $\mathbf A$ 的各元素，$\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$。轨迹是
$e^{\mathbf At}\mathbf{x}_0$，伴随量是
$\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$（即
$\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$ 的解），而由于
$\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$，梯度
:eqref:`eq_mdl-ode-adjoint-grad` 成为
$\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$。

单元格为 $T=2$ 手写了反向扫描 :eqref:`eq_mdl-ode-discrete-adjoint`。其输出的第一行把该扫描与同一程序在 $N=1000$ 步下的中心有限差分对照，这只告诉我们扫描写对了。要紧的距离是它到精确流梯度的距离。为此，单元格用梯形法则在 $2000$ 个区间上计算连续伴随积分，$\mathbf{a}$ 与 $\mathbf{x}$ 由矩阵指数给出，并在三个步数上与离散伴随比较。

```{.python .input #mdl-neural-odes-backpropagation-as-the-discrete-adjoint-1}
def loss_and_grad_unrolled(A, x0, T, N):
    """L = ||x_N||^2 / 2 through N unrolled Euler steps; dL/dA by hand-written
    reverse mode, the discrete adjoint."""
    h, xs = T / N, [x0]
    for _ in range(N):
        xs.append(xs[-1] + h * (A @ xs[-1]))   # forward sweep, tape the states
    a, gA = xs[-1].copy(), np.zeros_like(A)    # a_N = dL/dx_N = x_N
    for n in range(N - 1, -1, -1):             # backward sweep: one VJP per step
        gA += h * np.outer(a, xs[n])           # dL/dA += h a_{n+1} x_n^T
        a = a + h * (A.T @ a)                  # a_n = (I + hA)^T a_{n+1}
    return 0.5 * xs[-1] @ xs[-1], gA

T = 2.0
loss = lambda A: loss_and_grad_unrolled(A, x0, T, 1000)[0]
g_fd = np.array([(loss(A + 1e-5 * E) - loss(A - 1e-5 * E)) / 2e-5
                 for E in np.eye(4).reshape(4, 2, 2)]).reshape(2, 2)
gap_fd = np.abs(loss_and_grad_unrolled(A, x0, T, 1000)[1] - g_fd).max()
print(f'N =  1000: |backward sweep - central differences| = {gap_fd:.1e}')
n_quad = 2000                                  # continuous adjoint, trapezoid rule
ts = np.linspace(0.0, T, n_quad + 1)
xT = expm_eig(A, T) @ x0
AX = np.stack([np.outer(expm_eig(A.T, T - s) @ xT, expm_eig(A, s) @ x0)
               for s in ts])                   # a(s) x(s)^T
g_cont = (T / n_quad) * (AX[1:-1].sum(axis=0) + 0.5 * (AX[0] + AX[-1]))
for N in (100, 1000, 10000):
    gap = np.abs(loss_and_grad_unrolled(A, x0, T, N)[1] - g_cont).max()
    print(f'N = {N:5d}: |discrete - continuous adjoint|     = {gap:.1e}')
```

扫描与有限差分在约 $10^{-10}$ 的水平上一致，即差分本身的精度。它与流梯度的差距从 $2.9\times10^{-2}$ 降到 $2.8\times10^{-3}$ 再到 $2.8\times10^{-4}$，$N$ 每翻十倍缩小十倍，与标量情形一致。

### 内存与漂移

伴随 ODE 在每个反向步都需要 $\mathbf{x}(t)$，因为雅可比要在那里取值。有两种供给方式。像反向传播那样存储前向状态，代价是与 $N$ 成比例的内存。或者在 $\mathbf{a}$ 旁边从 $\mathbf{x}(T)$ 反向重新积分 $\dot{\mathbf{x}}=\mathbf{f}$，这使内存与 $N$ 无关，代价是每步多一次场评估。第二种选择听上去好得不像真的，最小的例子说明了原因：它会放大误差。

对 $\dot{x}=-\lambda x$（$\lambda>0$），反向积分解的是 $\dot{x}=+\lambda x$。因此存储的 $x(T)$ 中的绝对误差 $\delta$ 到达 $t=0$ 时已变成 $e^{\lambda T}\delta$。

$\delta$ 有多大？设想一个有两种模式的状态。一种以 $\lambda=50$ 的速率衰减——这是
:numref:`sec_mdl-stiffness-implicit` 中刚性例子的快速率——另一种几乎不动。设快模式沿对角线方向，于是每个坐标都含有它的一部分。到时刻 $T$，快模式已经消亡，被存储的坐标的量级为一，双精度对每个坐标在约 $10^{-16}$ 处舍入。舍入对模式一无所知：误差的一部分落在快方向上，于是 $\delta\approx10^{-16}$。重建的起点在 $T=0.25$ 时偏差 $2.7\times10^{-11}$，在 $T=0.5$ 时 $7\times10^{-6}$，在 $T=1$ 时达 $5\times10^{5}$，比状态本身还大。一个 double 约有十六位数字，而因子 $e^{50}\approx5\times10^{21}$ 比它多出五位。练习
:exref:`ex_mdl-odes-solvers-backward-reconstruction` 度量了这一增长。

对特征值实部为 $-0.5$ 的螺旋场，$T=2$ 上的因子只是 $e$。强烈收缩的前向流就是强烈扩张的反向流，因此重新积分以漂移为代价省下内存。对刚性场，*检查点法*（checkpointing，:numref:`subsec_mdl-checkpointing`）是更稳妥的选择。它只在少数几个检查点存储状态，并在其间的部分从其前面的检查点出发前向重算，因此从没有哪段是对着流反向积分的。每 $\sqrt N$ 步设一个检查点时，反向扫描约保存 $2\sqrt N$ 个状态，$N=1000$ 时是 $63$ 而非 $1000$，代价是一次额外的前向传播。

于是通往梯度的路有三条。我们会用哪一条？穿过求解器的反向传播，内存紧张时加检查点：它返回的是实际运行的程序的精确梯度。连续伴随是这个梯度收敛的目标，也是用来推理的公式。重新积分状态是最后的选择，留给非刚性的场。

## 连续归一化流
:label:`sec_mdl-continuous-normalizing-flows`

Neural ODE 移动点。而用极大似然训练的生成模型还必须说明它的每个输出有多大概率，所以现在我们沿着流追踪一个密度。

### 沿流的密度

把样本推过一个流，它就成了一个生成器：从简单密度 $p_0$ 中抽取 $\mathbf{x}(0)$ 并积分。用极大似然训练这样的生成器需要产出的密度。*归一化流*就是如此训练的可逆网络，其密度由
:numref:`sec_mdl-joint-distributions` 的换元公式得到：对可逆可微映射 $\mathbf{g}$（雅可比 $\mathbf J_{\mathbf{g}}$），

$$
\log p_{\textrm{out}}(\mathbf{g}(\mathbf{x}))
= \log p_{\textrm{in}}(\mathbf{x}) - \log \left|\det \mathbf J_{\mathbf{g}}(\mathbf{x})\right| .
$$
:eqlabel:`eq_mdl-ode-discrete-cov`

对数密度下降的量，是 $\mathbf{g}$ 在 $\mathbf{x}$ 附近拉伸体积的那个因子的对数。由许多层构成的归一化流，对每层每个样本都需要一个对数行列式。一般的行列式花费 $O(d^3)$ 次运算，对 $32\times32$ 彩色图像的 $d=3072$ 约为 $2\times10^{10}$。因此离散流把层限定为三角形雅可比（其行列式是对角元之积），或单位加低秩的雅可比，例如
$\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$。这两种行列式的代价都是 $O(d)$。

在连续时间里公式得到简化。先看一维。$\mathbb{R}$ 上的场 $\dot{x}=\theta x$ 的流是
$\Phi_t(x)=e^{\theta t}x$，它把每个区间拉伸 $e^{\theta t}$ 倍。被携带的密度要除以这个拉伸，于是
$\log p_t(x(t))=\log p_0(x_0)-\theta t$，且
$\tfrac{d}{dt}\log p_t(x(t))=-\theta$。数 $\theta$ 是场的 $1\times1$ 雅可比，因此也是它的迹。

螺旋是二维里的贯穿例子。它的流
$e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ 是一个旋转加一个 $e^{-t/2}$ 倍的收缩
（:numref:`sec_mdl-odes-solvers`）。圆盘被带到半径 $e^{-t/2}$ 倍的圆盘，面积乘 $e^{-t}$，而每条轨迹上的密度上升 $e^{t}$ 倍。这里
$\operatorname{tr}\mathbf A=-1$，于是对数密度的变化率又是负的迹。:numref:`fig_mdl-dyn-divergence-volume` 把它画在一个保面积场与一个扩面积场旁边：螺旋最深的那个圆盘在 $t=1.2$ 时只有最浅者面积的 $e^{-1.2}\approx0.30$。

![三个线性场的精确流携带的一个样本圆盘，画在 $t=0$、$0.6$ 与 $1.2$ 处（越深越晚）；虚线是圆心的轨迹。沿轨迹的密度按因子 $e^{-t\operatorname{tr}\mathbf A}$ 变化：在流收缩处上升（左，螺旋），在保面积的鞍点下形状改变但密度不变（中），在流扩张处下降（右）。](../img/mdl-dyn-divergence-volume.svg)
:label:`fig_mdl-dyn-divergence-volume`

### 瞬时换元

两个例子都是线性的，而且对数密度都以负迹的速率变化。一般情形需要关于行列式的一个事实：在一小步上，流映射接近恒等，而接近恒等的矩阵的行列式由其迹支配。

**引理。** *对任意方阵 $\mathbf J$，
$\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$。*

**证明。** 排列公式
（:numref:`subsec_mdl-determinant-general`）把行列式写成对所有排列的带符号求和，每项从每一行每一列各取一个元素。除恒等排列外的任何排列至少取到两个非对角元素，每个都是 $O(h)$ 量级，因此贡献 $O(h^2)$。恒等排列贡献
$\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$。$\blacksquare$

**命题（瞬时换元）。** *设
$\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$，$\mathbf{f}$ 在 $(\mathbf{x},t)$ 上连续可微、在 $\mathbf{x}$ 上全局 Lipschitz，从而每个流映射 $\Phi_t$ 都是带 $C^1$ 逆的 $C^1$ 双射（$C^1$ 场的解在初值上是 $C^1$ 的
:cite:`Hairer.Norsett.Wanner.1993`，而逆就是把场反向运行）。设 $\mathbf{x}(0)\sim p_0$，$p_0$ 为正的可微密度。那么 $\mathbf{x}(t)$ 的密度 $p_t$ 存在且为正，且沿每条轨迹* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

$$
\frac{d}{dt} \log p_t(\mathbf{x}(t))
= -\operatorname{tr}\!\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right)\!(\mathbf{x}(t), t).
$$
:eqlabel:`eq_mdl-ode-instant-cov`

**证明。** 密度的存在性来自把 :eqref:`eq_mdl-ode-discrete-cov` 应用于双射 $\Phi_t$，其正性来自 $p_0$ 为正以及具有可微逆的映射其雅可比非奇异。在一小段区间上，流由映射
$\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$ 推进。对 $\mathbf{x}$ 求导并用 $\mathbf J$ 的连续性，其雅可比为 $\mathbf{I}+h\mathbf J+o(h)$，其中 $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ 在 $(\mathbf{x}(t),t)$ 处取值，$o(h)$ 表示比 $h$ 更快消失的项。对这个单一映射应用 :eqref:`eq_mdl-ode-discrete-cov`，并用引理展开——引理容许这种扰动：把 $h\mathbf J$ 换成
$h\mathbf J+o(h)$ 只把行列式改变 $o(h)$。对小 $h$ 行列式接近 $1$，故为正，绝对值可以去掉：

$$
\begin{aligned}
\log p_{t+h}(\mathbf{x}(t+h))
&= \log p_t(\mathbf{x}(t)) - \log\det\!\big(\mathbf{I} + h\mathbf J + o(h)\big) \\
&= \log p_t(\mathbf{x}(t)) - h \operatorname{tr} \mathbf J + o(h),
\end{aligned}
$$

这里用了 $\log(1+u)=u+O(u^2)$。减去 $\log p_t(\mathbf{x}(t))$，除以 $h$，再让 $h\to0$。$\blacksquare$

这些假设看着比实际重。它们只要求每个流映射都是光滑双射，一个用 tanh 这类光滑 Lipschitz 激活的场就满足。命题的实质就是含迹的那一行。

雅可比的迹是场的*散度* $\nabla\cdot\mathbf{f}$，即流扩张体积的局部速率。场把样本摊开之处
（$\operatorname{tr}\mathbf J>0$），每条轨迹上的对数密度下降；场把样本压缩之处，它上升。沿轨迹积分
:eqref:`eq_mdl-ode-instant-cov` 得到

$$
\log p_T(\mathbf{x}(T))
= \log p_0(\mathbf{x}(0)) - \int_0^T \operatorname{tr}\!\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right) dt .
$$
:eqlabel:`eq_mdl-ode-cnf-likelihood`

离散流的对数行列式按层求和，如今变成了迹的一个积分。一个通过用任意 ODE 求解器积分对偶 $(\mathbf{x},\log p)$ 来计算它的模型，就是一个**连续归一化流**（CNF）:cite:`Chen.Rubanova.Bettencourt.ea.2018`。它对 $\mathbf{f}$ 的结构没有任何限制。要计算给定点 $\mathbf{x}(T)$ 的密度，从它出发把场反向积分到 $\mathbf{x}(0)$，途中累加迹，再在那里读出 $p_0$。扩散模型的似然正是这样计算的
（:numref:`sec_diffusion-design-space`）。公式里没有任何偏爱时间方向的东西：:numref:`sec_mdl-score-matching-diffusion-flow` 与
:numref:`sec_mdl-flow-matching-transport` 的生成器把噪声放在终止时刻、把数据放在 $t=0$，而同一个公式为它们服务。

对线性场，迹积分是 $t\operatorname{tr}\mathbf A$，把 :eqref:`eq_mdl-ode-cnf-likelihood` 与对映射 $e^{\mathbf At}$ 的
:eqref:`eq_mdl-ode-discrete-cov` 比较即得
$\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$。对可对角化的
$\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$，这个恒等式也能从特征值一行推出，

$$
\det e^{\mathbf At}=\det\big(\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}\big)=\prod_je^{\Lambda_{jj}t}=e^{t\operatorname{tr}\mathbf A},
$$
:eqlabel:`eq_mdl-ode-jacobi`

两个公式的比较对每个 $\mathbf A$ 都给出了它。

命题一次只沿一条轨迹陈述。对整个密度同时陈述的话，同一条定律就是流体力学的连续性方程，:numref:`sec_mdl-fokker-planck-probability-flow` 将推导它以及噪声所加的那一项。

### 检验迹积分

线性场对命题是个弱检验：它的迹是常数，积分不过是 $t\operatorname{tr}\mathbf A$。非线性场才是真正的检验，因为它的迹沿路径变化。取平面场
$\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$，有 $8$ 个隐藏单元和随机权重。它的雅可比与迹是显式的：

$$
\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1,
\qquad
\mathbf{s}=1-\tanh^2(\mathbf W_1\mathbf{x}+\mathbf{b}_1),
\qquad
\operatorname{tr}\mathbf J=\sum_is_i\,(\mathbf W_1\mathbf W_2)_{ii},
$$

这里用了迹的循环性质
$\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$。
单元格用 RK4 把对偶 $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ 积分到 $T=1$ 并保留路径。它打印途中遇到的最小与最大迹，然后把积分与 $\log|\det D\Phi_T|$ 比较，后者的雅可比 $D\Phi_T$ 由流映射本身的中心有限差分计算。

```{.python .input #mdl-neural-odes-checking-the-trace-integral-1}
n_hidden = 8
W1, b1 = rng.standard_normal((n_hidden, 2)), rng.standard_normal(n_hidden)
W2 = rng.standard_normal((2, n_hidden)) / np.sqrt(n_hidden)
field = lambda x: W2 @ np.tanh(W1 @ x + b1)
trJ = lambda x: np.sum((1 - np.tanh(W1 @ x + b1) ** 2)
                       * np.einsum('ij,ji->i', W1, W2))
aug = lambda z: np.append(field(z[:2]), trJ(z[:2]))  # d/dt (x, int tr J)
xa, N = rng.standard_normal(2), 200
zs = [np.append(xa, 0.0)]                      # RK4 path of (x, int tr J)
for _ in range(N):
    zs.append(rk4_step(aug, zs[-1], 1.0 / N))
zT, tr_path = zs[-1], [trJ(z[:2]) for z in zs]
D = np.zeros((2, 2))                           # D Phi_1 by central differences
for j in range(2):
    e = np.zeros(2); e[j] = 1e-5
    D[:, j] = (solve(rk4_step, field, xa + e, 1.0, N)
               - solve(rk4_step, field, xa - e, 1.0, N)) / 2e-5
logdet = np.log(abs(np.linalg.det(D)))
print(f'tr J along the path: from {min(tr_path):+.3f} to {max(tr_path):+.3f}')
print(f'trace integral {zT[2]:+.6f}  log|det D Phi| {logdet:+.6f}  '
      f'gap {abs(zT[2] - logdet):.1e}')
```

迹确实在动：第一行给出了它沿路径覆盖的区间。区间有多宽取决于权重的抽取。十分之一或更多是典型值，在某些抽取里区间包含零，于是流在路径的一段上扩张面积，在另一段上压缩它。然而积分与对数行列式在八位数字或更高精度上一致，这正是求解器与有限差分的精度。命题没有用到任何线性性。

### Hutchinson 迹估计器

上面对 $\operatorname{tr}\mathbf J$ 的公式用到了单层场的结构。对一般网络，迹需要 $\mathbf J$ 的 $d$ 个对角元素，代价是 $d$ 次反向模式传播，每个坐标一次。迹已经把一个 $O(d^3)$ 的行列式换成了 $d$ 次传播。一个随机投影把 $d$ 次传播换成一次，并返回无偏但有噪声的估计 :cite:`Hutchinson.1989`。

**命题（Hutchinson 估计器）。** *对任意矩阵
$\mathbf M\in\mathbb{R}^{d\times d}$ 和任意随机向量
$\boldsymbol\epsilon\in\mathbb{R}^d$，只要
$\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$——例如标准高斯向量，或各元素以等概率独立取 $\pm1$ 的 Rademacher 向量——就有*

$$
\operatorname{tr}(\mathbf M) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top \mathbf M \boldsymbol{\epsilon}\right].
$$
:eqlabel:`eq_mdl-ode-hutchinson`

**证明。** $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$，其中用到迹的循环性质与其线性性，后者使它可以与期望交换。$\blacksquare$

估计器只通过 $\boldsymbol\epsilon^\top \mathbf J$ 触及 $\mathbf J$，即一个向量–雅可比乘积，也就是以 $\boldsymbol\epsilon$ 为种子穿过 $\mathbf{f}$ 的一次反向模式传播；无须构造雅可比。对这个单隐藏层场，该乘积是显式的，

$$
\boldsymbol\epsilon^\top \mathbf J=\big((\boldsymbol\epsilon^\top \mathbf W_2)\odot\mathbf{s}\big)\,\mathbf W_1,
$$

它的代价约等于评估一次 $\mathbf{f}$。CNF 每评估一次场就计算一个这样的乘积，所以似然的代价是每次场评估多一次反向传播。这就是 :citet:`Grathwohl.Chen.Bettencourt.ea.2018` 命名为 FFJORD 的方法。

命题说的是探测的平均收敛到迹。它没说多快，而对单个探测而言这正是全部问题。记 $\mathbf S=(\mathbf J+\mathbf J^\top)/2$，一个 Rademacher 探测的方差是 $2\sum_{i\ne j}S_{ij}^2$，一个高斯探测的方差是
$2\sum_{i,j}S_{ij}^2$，即同一个和再加上对角项
（练习 :exref:`ex_mdl-odes-solvers-hutchinson-variance`）。迹只看到 $\mathbf J$ 的对角，而 Rademacher 探测的噪声只来自对角之外的部分。

让我们在一个 $d=50$、迹可预测的场上试一试估计器：一个带 $64$ 个 tanh 单元的随机单隐藏层部分，加一个指向原点的拉力，
$\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$。
它的雅可比是
$\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$，因此拉力对迹贡献 $-50$，随机部分贡献一个一阶量。拉力还给每个估计加上 $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$。对 Rademacher 探测这恰是 $-50$，全部噪声来自随机部分。对高斯探测，$\boldsymbol\epsilon^\top\boldsymbol\epsilon$ 本身是随机的，两个方差公式说明了它的代价。二者相差对角项
$2\sum_iS_{ii}^2$，而这里每个 $S_{ii}=J_{ii}$ 都接近 $-1$，所以高斯探测的方差应比 Rademacher 探测大约多出 $2\cdot50=100$。单元格对每种探测各抽 $m=1000$ 个，并用反向模式计算每个 $\boldsymbol\epsilon^\top\mathbf J$。

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-1}
d, n_hidden, m = 50, 64, 1000
W1 = rng.standard_normal((n_hidden, d)) / np.sqrt(d)
b1 = 0.1 * rng.standard_normal(n_hidden)
W2 = rng.standard_normal((d, n_hidden)) / np.sqrt(n_hidden)
x = rng.standard_normal(d)
s = 1 - np.tanh(W1 @ x + b1) ** 2
tr_tanh = np.sum(s * np.einsum('ij,ji->i', W1, W2))  # trace of W2 diag(s) W1
E = rng.choice([-1.0, 1.0], size=(m, d))         # Rademacher probes, one per row
E_gauss = rng.standard_normal((m, d))            # Gaussian probes, one per row
```

现在我们在 `x` 处对所有 $m = 1000$ 个 Rademacher 探测（`E`）和高斯探测（`E_gauss`）计算反向模式的向量–雅可比乘积 $\boldsymbol\epsilon_k^\top \mathbf{J}$，并把得到的迹估计
$\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ 及其单探测标准差与精确迹 `tr_tanh - d` 比较：

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab pytorch
W1t, b1t, W2t = (torch.tensor(w) for w in (W1, b1, W2))
field = lambda x: W2t @ torch.tanh(W1t @ x + b1t) - x
_, vjp = torch.func.vjp(field, torch.tensor(x))      # reverse mode at x
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    P = torch.tensor(P)
    rows = torch.func.vmap(vjp)(P)[0]                # row k: eps_k^T J
    est = (rows * P).sum(dim=1)                      # eps_k^T J eps_k
    sd = est.std(correction=0)
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{est.mean():+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab mxnet
xs = mnp.array(np.tile(x, (m, 1)))             # m copies of x, one per probe
W1m, b1m, W2m = (mnp.array(w) for w in (W1, b1, W2))
field = lambda xs: mnp.tanh(xs @ W1m.T + b1m) @ W2m.T - xs
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    P = mnp.array(P)
    xs.attach_grad()
    with autograd.record():
        ys = field(xs)
    ys.backward(P)                             # seed the backward pass with the probes
    est = (xs.grad * P).sum(axis=1)            # row k of xs.grad: eps_k^T J
    mean, sd = float(est.mean()), float(est.std())
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{mean:+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab tensorflow
xs = tf.constant(np.tile(x, (m, 1)))           # m copies of x, one per probe
field = lambda xs: tf.tanh(xs @ W1.T + b1) @ W2.T - xs
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    with tf.GradientTape() as tape:
        tape.watch(xs)
        ys = field(xs)
    rows = tape.gradient(ys, xs, output_gradients=tf.constant(P))  # eps_k^T J
    est = tf.reduce_sum(rows * P, axis=1)      # eps_k^T J eps_k
    mean, sd = float(tf.reduce_mean(est)), float(tf.math.reduce_std(est))
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{mean:+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-2}
#@tab jax
W1j, b1j, W2j = (jnp.array(w) for w in (W1, b1, W2))
field = lambda x: W2j @ jnp.tanh(W1j @ x + b1j) - x
_, vjp = jax.vjp(field, jnp.array(x))          # reverse mode at x
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    rows = jax.vmap(vjp)(jnp.array(P))[0]      # row k: eps_k^T J
    est = (rows * P).sum(axis=1)               # eps_k^T J eps_k
    mean, sd = float(est.mean()), float(est.std())
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{mean:+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

两个平均都落在各自标准误差的几个单位之内，正如无偏估计应有的样子。一个 Rademacher 探测的标准差约为 $5$，是迹的十分之一：一次反向传播把迹定位到百分之十，而精确值需要 $50$ 次传播。一个高斯探测的标准差约为 $11$，而 $11^2-5^2=96$，接近预测的 $100$。Rademacher 探测从不是更噪的那种，而在这里它们安静得多。

这百分之十属于这个场，而不属于估计器本身。没有拉力时，每个 Rademacher 估计会整体平移 $+50$：标准差仍是 $5$，但迹成了一阶量，单个探测对它几乎什么也说不出来。高维中的模型更像两种情形中的哪一种，是练习
:exref:`ex_mdl-odes-solvers-hutchinson-variance` 的主题。

一个似然需要的不止一个迹。它需要沿轨迹的积分
$\int_0^T\operatorname{tr}\mathbf J\,dt$，每个求解器步一个估计，而探测有两种供给方式：整个求解过程用一个固定探测，或每步换一个新探测。我们该期待什么？固定探测把和 $\sum_nh\,\mathbf J(\mathbf x_n)$ 看成一个矩阵，只估计一次迹，因此无论 $N$ 多大，它的噪声都是单次估计的噪声。新探测带来独立的误差，每个以 $h=1/N$ 加权，故其和的噪声以 $1/\sqrt N$ 下降。下一个单元格沿同一个场的一条欧拉轨迹跑到 $T=1$，取 $N=10$、$100$ 与 $1000$ 步，每种策略用 Rademacher 探测重复 $200$ 次，$\boldsymbol\epsilon^\top\mathbf J$ 取自上面的显式乘积。

```{.python .input #mdl-neural-odes-the-hutchinson-trace-estimator-3}
field = lambda x: W2 @ np.tanh(W1 @ x + b1) - x
diag_W1W2 = np.einsum('ij,ji->i', W1, W2)
for N in (10, 100, 1000):
    h, xs = 1 / N, [x]
    for _ in range(N - 1):                     # Euler trajectory x_0, ..., x_{N-1}
        xs.append(xs[-1] + h * field(xs[-1]))
    S = 1 - np.tanh(np.array(xs) @ W1.T + b1) ** 2  # s at every step, (N, n_hidden)
    exact = h * (S @ diag_W1W2).sum() - d      # h * sum_n tr J(x_n)
    held = np.broadcast_to(rng.choice([-1.0, 1.0], (200, 1, d)), (200, N, d))
    fresh = rng.choice([-1.0, 1.0], (200, N, d))
    row = f'N = {N:4d}: exact {exact:+.2f}'
    for name, P in (('held probe', held), ('fresh probes', fresh)):
        est = h * np.einsum('rnh,nh,rnh->r', P @ W2, S, P @ W1.T) - d  # eps^T eps = d
        row += f' | {name} {est.mean():+.2f}, sd {est.std():.2f}'
    print(row)
```

精确积分又接近 $-50$，两种策略的均值与它在抽样误差内一致：无论哪种方式估计都是无偏的。散布与预测相符。固定探测在每个 $N$ 下标准差都在 $5$ 到 $6$ 之间。新探测在 $N=10$ 时落到 $1.5$ 到 $1.8$，$N=100$ 时约 $0.5$ 到 $0.6$，$N=1000$ 时略低于 $0.2$：每一行里，都是固定探测的值除以 $\sqrt N$。

在 $N=1000$ 时新探测安静约三十倍，而代价相同。那为什么还会有人固定探测？因为固定探测让求解器面对的仍是一个常微分方程。$\boldsymbol\epsilon$ 固定时，估计
$\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$
是状态的确定函数，于是任何求解器都适用，自适应求解器可以控制误差，伴随方程给出梯度。若每次评估都用新探测，右端就是噪声，一个靠比较两次评估来决定步长的求解器就成了在比较两个随机数。我们的单元格之所以能用新探测，是因为它的欧拉步早已固定。FFJORD 固定探测，也就保留了噪声。

训练可以忍受这种噪声，因为训练从不需要精确的似然，只需无偏的似然。估计线性地进入对数似然，于是估计的对数似然及其梯度都是无偏的，而随机梯度对此别无所求
（:numref:`sec_mdl-stochastic-gradient-methods`）。探测的噪声像小批量的噪声一样，在小批量上、在迭代间被平均掉。一个固定探测给不出的，是单个点的似然。对数似然中 $5$ 的误差意味着密度中 $e^5\approx150$ 的因子，所以为此要么平均许多探测，要么沿固定的步长网格抽取新探测，要么直接算出精确的迹。

本节里唯一的噪声都在我们的探测中。轨迹本身是确定性的。扩散模型在每一步都向状态注入新的噪声，量级如 $\sqrt{h}$ 的增量会破坏本节所依赖的泰勒展开。积分这样的方程需要它自己的微积分
（:numref:`sec_mdl-sdes`）。

## 小结

残差块是一个欧拉步，而取步长收缩的同一个场就给出一个 Neural ODE，其精确流可逆，步数则留给求解器。两项收获都有限制：在 $\mathbb{R}$ 上流保持序，所以 $x\mapsto-x$ 需要第二个维度；而经由十步欧拉训练的场拟合的是十步程序，经由 RK4 训练的场拟合的是流，代价是四倍的场评估。损失对
$\mathbf{x}(T)$ 的梯度是
$(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ 沿轨迹的积分，其中伴随量 $\mathbf{a}$ 从
$\nabla\ell(\mathbf{x}(T))$ 出发反向解一个线性 ODE；穿过欧拉程序的反向传播对程序是精确的，且与该梯度相差 $O(h)$。把状态反向重新积分省内存，但对以速率 $\lambda$ 衰减的模式会把存储的误差放大 $e^{\lambda T}$ 倍。沿轨迹
$\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$：离散流需要行列式的地方，这里是一个迹。Hutchinson 估计器从每个探测一次向量–雅可比乘积得到迹，无偏但有噪声——训练能把噪声平均掉，而单个似然不能。

## 练习

1. [code] **流无法表示什么。** ● Lipschitz 常数为 $L$ 的场的两条轨迹满足
   $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$
   （:numref:`sec_mdl-odes-solvers` 的练习 :exref:`ex_mdl-odes-solvers-trajectory-separation`），而 :numref:`subsec_mdl-flow-order`
   证明了 $\mathbb{R}$ 上没有流能颠倒序
   :cite:`Dupont.Doucet.Teh.2019`。
    1. 设 $d=1$。用下界给出 $\Phi_T$ 严格递增的第二个证明，并证明
       $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$。序与距离这两个论断中，正文的命题给出的是哪一个，哪一个需要这个界？
    1. 训练例子把相距 $2$ 的圆上点 $(0,\pm1)$ 带到相距 $0.8$ 的 $(1.5,\pm0.4)$。证明：Lipschitz 常数为 $L$ 的场的精确时刻 $T$ 流要做到这一点，必须 $LT\ge\ln2.5\approx0.92$；而从 $2$ 拉伸到 $2.4$ 的长轴只给出 $LT\ge\ln1.2$。一个单隐藏层 tanh 场有 $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$，因为 $\tanh$ 是 $1$-Lipschitz 的。
       对 RK4 训练的场计算这个界并核对不等式。
    1. 把 $\mathbb{R}$ �入 $\mathbb{R}^2$ 为 $x\mapsto(x,0)$。证明：每个时间一映射把 $(x,0)$ 送到 $(-x,0)$（对每个 $x$）的线性场 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ 都有 $e^{\mathbf C}=-\mathbf{I}$。
       *提示：$e^{\mathbf C}$ 的特征值 $-1$ 来自 $\mathbf C$ 的特征值 $\mu$，且 $e^{\mu}=-1$，它不是实数。*找出一个轨迹是椭圆而非圆的这样的场。
    1. 修改训练单元格，用输入输出维度都是 $1$ 的场、$N=10$ 步欧拉，在 $[-1,1]$ 的 $64$ 个等距点上拟合映射 $x\mapsto-x$。训练出的模型输出什么？为什么损失会稳定在一个训练前就能预测的值？再用维度 $2$、输入 $(x,0)$、损失取第一坐标的场重复一次。
    1. 取 $N=1$、$h=1$ 再训练一次一维模型，并分别在 $N=1$ 和 $N=100$ 步（$h=0.01$）下评估它。把两个结果与命题及条件
       $hL<1$ 联系起来。
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

1. **带运行损失的伴随量。** ● 伴随方程
   :eqref:`eq_mdl-ode-adjoint` 与 :eqref:`eq_mdl-ode-adjoint-grad` 处理端点上的损失。像 :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 的动能量
   $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ 这样的正则项沿轨迹累积代价。设

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. 把 :eqref:`eq_mdl-ode-adjoint` 的变分证明推广，证明伴随量获得一个源项：
       $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$，且 $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$，并证明
       $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$。
    1. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 改为在状态中加入一个坐标 $E$，满足 $\dot{E} = \ell$、$E(0) = 0$，并把 $E(T)$ 加到端点损失上。把 :eqref:`eq_mdl-ode-adjoint` 应用于扩充状态 $(\mathbf{x},E)$，并证明它重现 (a)。
    1. 对动能量，$\ell = \|\mathbf{f}\|^2$。把
       $\nabla_{\mathbf{x}}\ell$ 写成一个向量–雅可比乘积。这样伴随 ODE 的一步需要穿过 $\mathbf{f}$ 的多少次反向模式传播？
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

1. [code] **反向重建轨迹。** ● 连续伴随可以通过把 $\mathbf{x}(t)$ 从 $\mathbf{x}(T)$ 出发与 $\mathbf{a}(t)$ 并排反向积分，从而免于存储前向状态。
   :numref:`sec_mdl-adjoint-method` 指出，以速率 $\lambda$ 衰减的模式此时会把存储的
   $\mathbf{x}(T)$ 中的误差 $\delta$ 放大到 $e^{\lambda T}\delta$。
    1. 设 $\mathbf R$ 为转角 $0.6$ 弧度的旋转，
       $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$。用
       $2000$ 步 RK4（`solve` 与 `rk4_step`）把 $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ 从 $(1,1)$ 积分到时刻 $T$，然后用负视界从结果反向积分同样长的时间。报告 $T=0.25$、$0.5$、$1$ 与 $2$ 的重建误差，并把它的增长与 $e^{50T}\delta$ 比较。哪个 $\delta$ 合适？为什么它更接近 $10^{-17}$ 而非正文的 $10^{-16}$？*提示：$\mathbf{x}(T)$ 的坐标有多大？*
    1. 用 $\mathrm{diag}(-50,-1)$ 本身重复。从 $T=0.5$ 起，它对起点的重建远比 $\mathbf C$ 精确。为什么？
    1. 激活检查点（:numref:`subsec_activation_checkpointing`）
       在轨迹每段起点存储状态。一种混合方案从段末的检查点出发反向积分来重建段内状态。对 (a) 的矩阵 $\mathbf C$，要使漂移 $e^{50T}\delta$（$\delta=10^{-16}$）保持在 $10^{-8}$ 以下，最长段长是多少？
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

1. **残差步的对数行列式。** ●● 瞬时换元 :eqref:`eq_mdl-ode-instant-cov` 是无穷小步的极限。有限的残差步
   $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ 需要它的精确对数行列式，如 :citet:`Behrmann.Grathwohl.Chen.ea.2019` 的可逆残差网络。
    1. 设 $\mathbf{g}$ 是常数为 $c<1$ 的 Lipschitz 映射。对 $d=1$，:numref:`subsec_mdl-flow-order` 的一行论证（$hL<1$ 时欧拉步递增）表明 $F$ 严格递增，从而是单射。对一般的 $d$，把 $F(\mathbf{x})=\mathbf{y}$ 写成关于 $\mathbf{x}$ 的不动点方程，并像 Picard--Lindelöf 的证明那样用 Banach 不动点定理证明 $F$ 是 $\mathbb{R}^d$ 上的双射。不动点迭代收敛多快？
    1. 证明 $\|\mathbf J_{\mathbf{g}}\|\le c$，其中 $\mathbf J_{\mathbf{g}}$ 是 $\mathbf{g}$ 的雅可比，并用 $\mathbf J_{\mathbf{g}}$ 的特征值证明

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. 欧拉步有 $\mathbf{g}=h\mathbf{f}$ 与 $\mathbf J_{\mathbf{g}}=h\mathbf J$。把 $\log\det(\mathbf{I}+h\mathbf J)$ 与 :eqref:`eq_mdl-ode-cnf-likelihood` 每步累加的项 $h\operatorname{tr}\mathbf J$ 比较。每步的差有多大？在 $T/h$ 步上总共有多大？
    1. Hutchinson 估计器 :eqref:`eq_mdl-ode-hutchinson` 用
       $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$ 估计
       $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$。截断到 $K$ 项的级数每个探测需要多少次向量–雅可比乘积？
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

1. [code] **Hutchinson 估计器的方差。** ● 估计器
   :eqref:`eq_mdl-ode-hutchinson` 用单个探测 $\boldsymbol{\epsilon}$ 以
   $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 估计 $\operatorname{tr}\mathbf M$。设 $\mathbf S=(\mathbf M+\mathbf M^\top)/2$，则
   $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol\epsilon$。
    1. 证明 $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ 的方差在高斯探测下是 $2\|\mathbf S\|_F^2$，在 Rademacher 探测下是 $2\sum_{i\neq j}S_{ij}^2$。对哪些矩阵单个 Rademacher 探测是精确的？
    1. 从 Hutchinson 实验的权重和那个点出发，显式构造带拉力的场的雅可比
       $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$
       （它是 $50\times50$ 的）。计算两个方差，并把它们的平方根与实验打印的两个单探测标准差比较。每种分布需要多少探测才能达到 $0.01$ 的标准误差？
    1. 在 CNF 中，$\mathbf M$ 是维度 $d$ 的雅可比 $\partial\mathbf{f}/\partial\mathbf{x}$。假设所有元素量级相当。当对角元素同号时，单探测的相对标准误差
       $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ 随 $d$ 如何标度？当它们的符号随机时呢？
    1. 训练时，小批量中的 $B$ 个点各有自己的轨迹和自己的固定探测。平均对数似然的噪声如何依赖 $B$？$B$ 取多少时，它与单点用新探测在 $N=100$ 步下的噪声相当？
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

1. [code] **离散伴随与连续伴随。** ●● 穿过求解器的反向传播对实际执行的程序求导，而施加在伴随 ODE :eqref:`eq_mdl-ode-adjoint` 上的求解器近似精确流的梯度 :cite:`Kidger.2022`。对雅可比为
   $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$、前向状态为
   $\mathbf{x}_n$ 的自治场，逐步比较两条递推。
    1. 对前向欧拉，离散伴随
       :eqref:`eq_mdl-ode-discrete-adjoint` 计算
       $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$，而伴随 ODE 从 $t_{n+1}$ 退回 $t_n$ 的一步显式欧拉计算
       $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$。对光滑的 $\mathbf{f}$ 给出两个更新之差的界。对线性场二者重合，正文说过此时它与流梯度的差距就是欧拉法自身的误差。对标量程序 $x_N=(1+h\theta)^Nx_0$ 把这一点说清楚：证明该递推算出的正是正文找到的梯度 $T\,x_N^2/(1+h\theta)$，且它等于
       $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$。
    1. 对 Heun 的一步
       $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$（其中 $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$）求导，得到其离散伴随递推。证明这条递推是伴随 ODE 从 $t_{n+1}$ 到 $t_n$ 的一个 Heun 步，只是其中
       $\mathbf J(\mathbf{x}_{n+1})$ 被换成了 $\mathbf J(\mathbf{u}_n)$。两个更新在 $h$ 的哪一阶上不同？
    1. 对线性场 $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$，一步 RK4 把状态乘以 $R(h\mathbf A)$，其中
       $R(z)=1+z+z^2/2+z^3/6+z^4/24$ 是 RK4 的稳定函数
       （:numref:`sec_mdl-euler-runge-kutta`；那里的练习
       :exref:`ex_mdl-odes-solvers-rotating-modes` 在虚轴上研究了它）。证明 RK4 的离散伴随是伴随 ODE 的一个 RK4 步。
    1. 把 `loss_and_grad_unrolled` 的欧拉步换成 RK4 步，并用中心有限差分而非手写反向扫描来计算展开损失的梯度。在 $N=5$、$10$、$20$、
       $40$ 与 $80$ 步下度量它到连续伴随梯度 `g_cont` 的差距。计算 `g_cont` 的梯形法则用
       `n_quad = 2000` 个区间，只精确到约 $10^{-7}$，所以先把它加密。你量到的斜率是多少？经由一个 $p$ 阶求解器计算的梯度继承什么阶？
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

1. [code] **Liouville 公式。** ●● 瞬时换元沿一条轨迹追踪了密度。本练习从流映射自身的雅可比 $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ 出发，用第二种方法证明它。
    1. 对
       $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$
       关于 $\mathbf{x}_0$ 求导，得到变分方程
       $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$（$\mathbf M(0)=\mathbf{I}$）。
    1. 对可逆的 $\mathbf M(t)$ 证明 Jacobi 公式
       $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$。*提示：写
       $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$
       并使用引理。*
    1. 由此推出
       $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$，并对施加在双射 $\Phi_T$ 上的离散换元 :eqref:`eq_mdl-ode-discrete-cov` 推导 :eqref:`eq_mdl-ode-cnf-likelihood`。对线性场，结果就是公式 :eqref:`eq_mdl-ode-jacobi`。
    1. 用 RK4 把 $\dot{\mathbf M}=\mathbf J\mathbf M$ 与 :numref:`sec_mdl-continuous-normalizing-flows` 的
       $8$ 单元 tanh 场并排积分，在检验迹积分的单元里做（在 Hutchinson 实验重用其权重名之前），并把
       $\log|\det \mathbf M(1)|$ 与迹积分以及那个单元打印的对数行列式比较。
   :exlabel:`ex_mdl-neural-odes-liouville`

[Discussions](https://d2l.discourse.group/t/36868)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.3]{.kicker}

Neural ODEs, Adjoint Sensitivity, and Continuous Flows<br>**continuous-depth ResNets · Pontryagin adjoint ODE · Liouville trace rule · Hutchinson FFJORD**
:::
:::

::: {.slide title="Why Discrete Normalizing Flows Hit an O(d³) Wall"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
用极大似然训练一个可逆离散层 $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ 需要雅可比行列式：

$$\log p_{\text{out}}(\mathbf{g}(\mathbf{x})) = \log p_{\text{in}}(\mathbf{x}) - \log\left|\det \mathbf{J}_{\mathbf{g}}(\mathbf{x})\right|$$

- **$O(d^3)$ 的行列式之墙：** 对 $32 \times 32$ 的 RGB 图像（$d = 3072$），$\det\mathbf{J}_{\mathbf{g}}$ 每层花费约 $2 \times 10^{10}$ 次 FLOPs，迫使层退化为三角形/耦合结构。
- **连续时间的出路：** 把离散层换成 $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$，就把 $\log|\det\mathbf{J}|$ 化成了**迹**积分 $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$，用 1 次 VJP 无偏估计。
:::

::: {.col .fig}
@fig:ch38-dyn-cubic-det-vs-trace
:::
:::
:::

::: {.slide title="Residual Networks as Forward Euler Discretizations"}
[From ResNets to ODEs]{.kicker}

把残差块与 ODE 的一步前向欧拉并排，可以看出 ResNet 就是一个步长 $h = 1$ 的离散化动力系统：

::: {.cols .vc}
::: {.col}
- **离散残差块（$l = 0, \ldots, L-1$）：**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$
- **前向欧拉步（$t_n = nh$）：**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$
- **步与流之间的质的鸿沟：** 对 $\dot{x} = -x$，精确流 $\Phi_t(x) = e^{-t}x$ 对每个 $t \in \mathbb{R}$ 都是光滑双射，而取 $h = 1$ 的一步欧拉把 $x \mapsto x - x = 0$，将整个 $\mathbb{R}$ 塌缩到原点。
:::

::: {.col .fig}
![](../img/mdl-dyn-resnet-as-euler.svg)
:::
:::
:::

::: {.slide title="The Neural ODE Limit: Four Gains and Four Catches"}
[The Continuous Model]{.kicker}

::: {.cols .vc}
::: {.col}
取连续极限 $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$，是用四项实践代价换来四项理论收获：

- **1. 双射流 $\Phi_T$** $\leftrightarrow$ 不相交的路径保持一维序。
- **2. 测试时可自适应的求解器** $\leftrightarrow$ 粗糙的欧拉训练拟合的是离散程序。
- **3. $O(1)$ 内存的伴随 ODE** $\leftrightarrow$ 反向状态积分把舍入误差放大 $e^{\lambda T}$ 倍。
- **4. 迹似然 $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ Hutchinson 探测引入蒙特卡洛方差。
:::

::: {.col .fig .big}
@fig:ch38-dyn-neural-ode-gains-catches
:::
:::
:::

::: {.slide title="Catch 1: Continuous Flows on the Line Preserve Order"}
[Topological Expressivity]{.kicker}

由于 Lipschitz ODE 的轨迹在时空中不能相交，一维 Neural ODE 的表达能力严格弱于一步残差块：

::: {.cols .vc}
::: {.col}
- **$\mathbb{R}$ 上的严格单调性：** 若 $x < y$，它们在 $\dot{z} = f(z, t)$ 下的轨迹永不可能相遇（把 Picard–Lindelöf 唯一性反着应用到任何交点上），因此对所有 $T > 0$ 有 $\Phi_T(x) < \Phi_T(y)$。
- **为什么反射 $x \mapsto -x$ 在一维失败：** 交换 $-1$ 与 $+1$ 颠倒了序。带 $f(x) = -2x$ 的离散残差步 $x + f(x)$ 能做到 $x \mapsto -x$，因为 $hL = 2 > 1$，一步跳过了交点。
- **二维增广的补救：** 嵌入 $x \mapsto (x, 0) \in \mathbb{R}^2$ 并用 $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ 旋转，得 $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$，沿不相交的半圆把 $(x, 0) \to (-x, 0)$。
:::

::: {.col .fig}
![](../img/mdl-dyn-flow-order.svg)
:::
:::
:::

::: {.slide title="Discretize-Then-Optimize: Training Through a Solver"}
[Training Setup]{.kicker}

要把单位圆上的 $64$ 个点映到中心在 $(1.5, 0)$、半轴为 $(1.2, 0.4)$ 的椭圆上，我们直接穿过 $N = 10$ 步展开（$h = 0.1$）反向传播来训练一个 32 单元的 `tanh` 网络，求解器取 **Euler** 或 **RK4**：

@!odes-solvers-neural-ode-train

::: {.d2l-note}
以训练它们所用的 10 步目标衡量，两次运行都把端点 MSE 从 $O(1)$ 降到 $10^{-5}$ 以下。
:::
:::

::: {.slide title="Catch 2: Did We Learn a Continuous Flow or a Program?"}
[Test-Time Refinement]{.kicker}

如果用更细的步数（$N = 100$ 与 $N = 1000$，保持 $Nh = 1$）评估训练出的向量场以逼近其真实的连续时刻一流，或者检验前向–反向往返的可逆性，会发生什么？

@!mdl-neural-odes-training-through-the-solver-1

- **欧拉训练出的是 10 步程序：** 细化步长反而让欧拉训练的网络*变差*（误差从 $9 \times 10^{-4}$ 跳到 $2 \times 10^{-2}$），因为它的权重为粗糙的 $h = 0.1$ 截断误差做了补偿。
- **RK4 训练出的是真正的流：** 由于 10 步 RK4 已精确到工作精度，其端点误差在所有步数 $N \in \{10, 100, 1000\}$ 下都保持不变（约 $10^{-3}$）。
- **离散往返误差：** 先 $N$ 步前向欧拉、再 $N$ 步反向欧拉，落点偏离 $\mathbf{x}_0$ 的量级为 $O(h) = O(1/N)$（$5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$）。
:::

::: {.slide title="Three Paradigms for Training Continuous Vector Fields"}
[Computational Trade-Offs]{.kicker}

::: {.cols .vc}
::: {.col}
- **展开的前向欧拉（$N = 10$）：** 花费 $10$ 次前向 $+ 10$ 次反向评估和 $O(N)$ 内存，但拟合的是粗糙的 10 步离散化（测试时细化 $N$ 反而增大误差）。
- **展开的经典 RK4（$N = 10$）：** 花费 $40$ 次前向 $+ 40$ 次反向评估，在所有测试求解器下都以 $O(h^4)$ 匹配真实的连续流。
- **Score 与 Flow Matching（§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}）：** 直接对闭式目标做回归，**1 次前向 + 1 次反向评估**、$O(1)$ 内存，训练循环中没有任何 ODE 求解器。
:::

::: {.col .fig .big}
@fig:ch38-dyn-three-training-paradigms
:::
:::
:::

::: {.slide title="Continuous Backpropagation: The Adjoint State a(t)"}
[The Adjoint Method]{.kicker}

在离散网络中，反向模式自动微分把敏感度 $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ 从第 $l+1$ 层向后传到第 $l$ 层。在连续时间里，我们在每个时刻 $t \in [0, T]$ 追踪**伴随状态**：

$$\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)} \in \mathbb{R}^d, \qquad \text{with terminal condition } \mathbf{a}(T) = \nabla_{\mathbf{x}}\ell(\mathbf{x}(T))$$

- **标量算例（$\dot{x} = \theta x$，$x(0) = x_0$，$\mathcal{L} = \frac{1}{2}x(T)^2$）：**
  - **直接求导：** 由于 $x(T) = e^{\theta T}x_0$，$\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$（在 $\theta = T = x_0 = 1$ 时 $= e^2 \approx 7.389$）。
  - **伴随视角：** 时刻 $t$ 的状态扰动 $\delta x(t)$ 被剩余的流 $e^{\theta(T-t)}$ 放大到时刻 $T$，故 $a(t) = e^{\theta(T-t)}x(T)$，它满足反向 ODE $\dot{a}(t) = -\theta a(t)$。
:::

::: {.slide title="Scalar Adjoint Geometry: Constant Product a(t)x(t)"}
[Adjoint Geometry]{.kicker}

参数扰动 $\delta\theta$ 在时刻 $t$ 把速度改变 $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$，而伴随量 $a(t)$ 把这个扰动换算成它对 $\mathcal{L}$ 的最终影响：

::: {.cols .vc}
::: {.col}
- **前向状态增长：** $x(t) = e^{\theta t}x_0$ 从 $t = 0$ 到 $T$ 指数增长。
- **反向伴随衰减：** $a(t) = e^{\theta(T-t)}x(T)$ 从 $T$ 向 $0$ 倒着增长（正着读时在缩小）。
- **乘积中的精确抵消：**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$
:::

::: {.col .fig}
![](../img/mdl-dyn-adjoint-timeline.svg)
:::
:::
:::

::: {.slide title="Pontryagin's Continuous Adjoint Equations"}
[General Theorem]{.kicker}

::: {.cols .vc}
::: {.col}
对 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 与终端损失 $\mathcal{L} = \ell(\mathbf{x}(T))$，伴随量 $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ 与参数梯度从 $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ 出发沿时间反向求解：

$$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t), \qquad \frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^{\!\top}\mathbf{a}(t)\,dt$$

- **每步一次 VJP：** 两个乘积都是以 $\mathbf{a}(t)$ 为种子的标准反向模式向量–雅可比乘积，从不构造 $d \times d$ 的雅可比。
:::

::: {.col .fig}
@fig:ch38-dyn-pontryagin-adjoint-vjp
:::
:::
:::

::: {.slide title="Variational Proof of the Continuous Adjoint Equations"}
[Derivation]{.kicker}

反向伴随 ODE 中为什么会出现负号和转置雅可比 $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$？

1. **线性化参数扰动（$\delta\boldsymbol{\theta}$）：** 对 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ 求导可知轨迹扰动 $\delta\mathbf{x}(t)$ 如何从 $\delta\mathbf{x}(0) = \mathbf{0}$ 演化：
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$
2. **对配对 $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$ 求导：** 由乘积法则，取 $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ 会让状态耦合项完全抵消：
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol\theta}\delta\boldsymbol\theta = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol\theta}\delta\boldsymbol\theta$$
3. **从 $0$ 到 $T$ 积分：** 用 $\delta\mathbf{x}(0) = \mathbf{0}$ 与 $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$ 得 $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$。
:::

::: {.slide title="Discretize-Then-Optimize vs. Optimize-Then-Discretize"}
[Discrete vs. Continuous Adjoint]{.kicker}

::: {.cols .vc}
::: {.col}
- **先离散再优化（反向传播）：** 经由 $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ 精确地对 $N$ 步欧拉程序求导（每 $\sqrt{N}$ 步设一个检查点，约保存 $2\sqrt{N}$ 个状态）。
- **先优化再离散化（连续伴随）：** 反向积分 $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$；若无检查点而反向重新积分 $\mathbf{x}(t)$，收缩模式 $\lambda = 50` 会把 `fp64` 舍入放大 $e^{50T} \approx 5 \times 10^{21}$ 倍。
:::

::: {.col .fig .big}
@fig:ch38-dyn-discrete-vs-cont-adjoint
:::
:::
:::

::: {.slide title="Measuring Discrete vs. Continuous Adjoints in 2D"}
[Numerical Verification]{.kicker}

对平面螺旋 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$，取损失 $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$（$T = 2$），连续伴随积分为 $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$：

@!mdl-neural-odes-backpropagation-as-the-discrete-adjoint-1
:::

::: {.slide title="Catch 3: Backward Integration Amplifies Drift by e^(λT)"}
[Memory vs. Numerical Drift]{.kicker}

反向伴随传播中评估雅可比 $\mathbf{J}(\mathbf{x}(t))$ 需要前向状态 $\mathbf{x}(t)$。如果丢弃前向记录带，以 $O(1)$ 内存从 $\mathbf{x}(T)$ 反向重新积分 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$，会出什么问题？

- **前向收缩 = 反向爆炸：** 稳定的前向模式 $\dot{x} = -\lambda x$（$\lambda > 0$）从 $T$ 积分回 $0$ 时变成不稳定模式 $\dot{x} = +\lambda x$。
- **Float64 舍入的灾难性放大：** 在刚性模式 $\lambda = 50$ 上，存储的终端状态 $\mathbf{x}(T)$ 中量级 $\delta \approx 10^{-16}$ 的 `float64` 舍入会增长到 $e^{50T}\delta$：
  - 在 $T = 0.25$：漂移为 $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$。
  - 在 $T = 1.00$：漂移为 $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$（轨迹与梯度完全被毁）。

::: {.d2l-note .rule}
**系统最佳实践：** 使用**先离散再优化**（穿过求解器做反向传播）并每 $\sqrt{N}$ 步加**激活检查点**——对 $N = 1000$ 只保存 $2\sqrt{N} \approx 63$ 个状态，且沿时间*前向*重算各段，这样从没有哪个模式被逆着它的稳定方向积分。
:::
:::

::: {.slide title="Liouville's Equation: Instantaneous Change of Variables"}
[Continuous Normalizing Flows]{.kicker}

::: {.cols .vc}
::: {.col}
在一小步 $h$ 上，流雅可比 $\mathbf{I} + h\mathbf{J} + o(h)$ 满足 $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$。令 $h \to 0$ 得 **Liouville 迹法则**：

$$\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}(\mathbf{x}(t), t)\right) = -\nabla \cdot \mathbf{f}(\mathbf{x}(t), t)$$

- **消灭 $O(d^3)$ 行列式：** 只用一阶迹就沿轨迹积分对数密度。
:::

::: {.col .fig}
@fig:ch38-dyn-liouville-near-identity
:::
:::
:::

::: {.slide title="Divergence as Volume Contraction and Density Change"}
[Geometric Intuition]{.kicker}

把 $-\operatorname{tr}(\mathbf{J})$ 从 $0$ 到 $T$ 积分，就把 $O(d^3)$ 的逐层对数行列式之和换成了一个路径积分：

$$\log p_T(\mathbf{x}(T)) = \log p_0(\mathbf{x}(0)) - \int_0^T \operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}(\mathbf{x}(t), t)\right)dt$$

![](../img/mdl-dyn-divergence-volume.svg)

- **线性特例（Jacobi 公式）：** 对 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$，$\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$。在收缩螺旋上（$\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$），圆盘面积在 $t = 1.2$ 时缩为 $e^{-1.2} \approx 0.30$ 倍，而每条轨迹上的密度升至 $e^{+1.2} \approx 3.32$ 倍。
:::

::: {.slide title="Verifying the Trace Integral Along a Nonlinear Flow"}
[Numerical Verification]{.kicker}

对非线性 8 单元 `tanh` 向量场 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$，散度 $\operatorname{tr}\mathbf{J}(\mathbf{x})$ 沿轨迹连续变化，但其 RK4 时间积分与有限差分对数行列式 $\log|\det D\Phi_1(\mathbf{x}_0)|$ 在 8 位数字上一致：

@!mdl-neural-odes-checking-the-trace-integral-1
:::

::: {.slide title="Hutchinson's Trace Estimator and FFJORD"}
[Stochastic Trace Estimation]{.kicker}

::: {.cols .vc}
::: {.col}
对任何满足 $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$ 的各向同性探测 $\boldsymbol{\epsilon}$，**Hutchinson 估计器**用**一次**反向模式 VJP 计算 $\operatorname{tr}(\mathbf{J})$：

$$\mathbb{E}\!\left[\boldsymbol{\epsilon}^\top \mathbf{J} \boldsymbol{\epsilon}\right] = \operatorname{tr}\!\left(\mathbf{J}\,\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top]\right) = \operatorname{tr}(\mathbf{J})$$

- **Rademacher（$\epsilon_i \in \{\pm 1\}$）胜过高斯：** 由于 $\epsilon_i^2 \equiv 1$ 是确定性的，Rademacher 探测的**对角方差为零**（$2\sum_{i \neq j} S_{ij}^2$，而高斯为 $2\sum_{i,j} S_{ij}^2$）。
:::

::: {.col .fig}
@fig:ch38-dyn-hutchinson-rademacher
:::
:::
:::

::: {.slide title="Benchmarking Rademacher vs. Gaussian Probes in d = 50"}
[Estimator Variance]{.kicker}

在 $d = 50$ 维的 $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ 上，$-\mathbf{x}$ 拉力给每个对角元素 $J_{ii}$ 贡献 $-1$（$\operatorname{tr}\mathbf{J} \approx -50$）。由于对 Rademacher 探测 $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ 是确定性的，它们避开了高斯探测 $2\sum_i J_{ii}^2 \approx 100$ 的对角方差惩罚：

@!mdl-neural-odes-the-hutchinson-trace-estimator-2
:::

::: {.slide title="Catch 4: Held Probes vs. Fresh Probes on a Path"}
[FFJORD Design Trade-Off]{.kicker}

跨 $N$ 个求解器步积分 $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ 时，应该整条轨迹固定一个探测 $\boldsymbol{\epsilon}$，还是每步新抽一个 $\boldsymbol{\epsilon}_n$？

@!mdl-neural-odes-the-hutchinson-trace-estimator-3

- **新探测（$\text{SD} \propto 1/\sqrt{N}$）：** 独立的步误差被平均掉（SD 从 $N=10$ 时的 $1.7$ 降到 $N=1000$ 时的 $0.17$），但向 ODE 右端注入白噪声，破坏自适应步长控制器。
- **固定探测（FFJORD 标准）：** 固定 $\boldsymbol{\epsilon}$ 使扩充后的 ODE 对 RK45 和伴随反向传播保持确定且光滑，而小批量 SGD 在样本与迭代间平均掉 $O(1)$ 的探测方差。
:::

::: {.slide title="Invertible Residual Blocks vs. Continuous Flows"}
[Discrete Contraction Series]{.kicker}

如果保留离散残差步 $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$ 而不取 $h \to 0$ 的连续极限呢？

- **Banach 压缩可逆性（$c < 1$）：** 若 $\mathbf{g}$ 的 Lipschitz 常数为 $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$（谱归一化），则 $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ 是压缩映射，$F$ 成为全局双射，其逆由几何速率 $c^k$ 的不动点迭代计算。
- **幂级数对数行列式（i-ResNet）：** 当 $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$ 时，把 $\log(1 + \lambda_i)$ 在 $\mathbf{J}_{\mathbf{g}}$ 的特征值上展开，离散对数行列式可写成一个无穷迹级数：
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$
- **为什么连续流赢：** 离散可逆 ResNet 必须约束 $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$，且每层要付 $K$ 次串行 VJP 来截断幂级数；而连续归一化流**只需要 $k = 1$ 的线性迹项** $h\operatorname{tr}(\mathbf{J})$，没有任何 Lipschitz 上限。
:::

::: {.slide title="Running-Cost Adjoints and Kinetic Energy Regularization"}
[Extending the Adjoint ODE]{.kicker}

实践中，连续归一化流常在终端损失 $\ell_T(\mathbf{x}(T))$ 之外加一个运行积分惩罚 $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$，以鼓励笔直、非刚性的轨迹：

- **带运行源项的伴随 ODE：** 推广变分证明会加进 $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$，作为沿反向传播持续注入敏感度的连续源项：
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$
- **动能与雅可比 Frobenius 正则（RNODE）：** 惩罚 $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ 能避免弯曲、刚性的轨迹，并把自适应求解器的评估次数降低数个数量级。
:::

::: {.slide title="Concept Check: Expressivity, Adjoints, and Densities"}
[Concept Check]{.kicker}

检验你对 Neural ODE 与连续归一化流的掌握：

1. **一维流的障碍：** 为什么单层残差块 $x \mapsto x - 3x = -2x$ 能翻转实数线的定向，而 $\mathbb{R}$ 上任何 Lipschitz Neural ODE $\dot{x} = f(x, t)$ 都无法把 $(-1, 1) \mapsto (2, -2)$？
2. **检查点与反向积分：** 在一个以 $\lambda = 50$ 快速衰减、$T = 1$ 的系统上，为什么激活检查点保持稳定，而反向状态重积分会丢尽 `float64` 的全部 16 位精度？
3. **迹估计器的选择：** 对对角雅可比 $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$，单个 **Rademacher** Hutchinson 探测 $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$ 的方差是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在一维，$-1$ 与 $+1$ 的连续轨迹要在某个中间时刻 $s \in (0, T)$ 相交才能颠倒序，这违反 Picard–Lindelöf 唯一性。而 $hL = 3 > 1$ 的离散步一步就跨过了原点。
2. 检点在前向传播时保存状态，只沿时间**前向**重算短段（$e^{-50\Delta t}$ 收缩误差），从不在 $e^{+50T} \approx 5 \times 10^{21}$ 爆炸的方向上反向积分。
3. **零。** 对对角矩阵，所有 $i \ne j$ 都有 $S_{ij} = 0$，而 $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$，单个 Rademacher 探测即精确。
:::
:::

::: {.slide title="Summary: Neural ODEs, Adjoints, and Continuous Flows"}
[Key Takeaways]{.kicker}

| 组件 | 连续方程 | 计算代价与实践权衡 |
| :--- | :--- | :--- |
| **Neural ODE 前向映射** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | 双射映射 $\Phi_T$；需要精确求解器（RK4）或直接回归才能学到真正的流 |
| **连续伴随 ODE** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$，$\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | 每步 1 次 VJP 反向传播敏感度；用前向检查点避免 $e^{\lambda T}$ 漂移 |
| **参数梯度** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | 穿过欧拉的反向传播对离散程序精确，与流梯度相差 $O(h)$ |
| **瞬时对数密度** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | 用迹的一维路径积分替代 $O(d^3)$ 的离散雅可比行列式 |
| **Hutchinson 迹（FFJORD）** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$（$\epsilon_i \in \{\pm 1\}$） | 每步 1 次 VJP 得无偏迹；Rademacher 探测消除对角方差 |
:::

