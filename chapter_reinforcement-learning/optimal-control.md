# 最优控制、LQR 与模型预测控制
:label:`sec_optimal_control`

动态规划（:numref:`sec_valueiter`）通过反复扫过一张含十六个状态值的表格，直到 贝尔曼 最优方程在每个格子都成立，从而解决了湿滑坡面问题；此后的一切方法，从 Q-learning 到行为克隆，都保持着每状态一行的表格。当状态是位置、角度与速度组成的连续向量 $\mathbf{x}_t \in \mathbb{R}^d$（如 :numref:`sec_mdp` 中的车辆），动作是经由已知动力学 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 起作用的连续控制 $\mathbf{u}_t \in \mathbb{R}^m$ 时，会发生什么？网格无法扩展：把 $d$ 个坐标各分成 $100$ 个区间就会产生 $100^d$ 个格子，这正是 贝尔曼 的*维数灾难* :cite:`BellmanDPBook`。

控制理论早在深度强化学习之前，就已在连续状态与动作空间中解决了这一问题，起点是 :citet:`Kalman.1960` 的一个代数观察。当转移动力学对状态与控制都是线性的、一步代价对二者都是二次的，贝尔曼 的后向动态规划在每一步都保持价值函数的二次型。精确价值函数 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ 由一个对称的 $d \times d$ 矩阵 $\mathbf{P}_t$ 参数化，只含 $d(d+1)/2$ 个独立数，而非 $100^d$ 个条目的表格。贝尔曼备份约化为 *Riccati 递归*，最优策略则是线性状态反馈律 $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$：这就是*线性二次调节器*（LQR） :cite:`Kalman.1960,Anderson.Moore.2007`。

大多数物理系统是非线性的，而且执行器会饱和。两个想法把 LQR 扩展到非线性连续控制，构成现代轨迹优化与机器人技术的骨干 :cite:`Tedrake.2023,Bertsekas.2025`。第一，*迭代 LQR*（iLQR） :cite:`Li.Todorov.2004` 反复在候选轨迹附近线性化非线性动力学、二次化代价，在后向扫描中求解一个时变 LQR 问题，再于前向扫描中改进轨迹。第二，*模型预测控制*（MPC） :cite:`Rawlings.Mayne.Diehl.2017` 把有限时域轨迹优化变成闭环策略：在每一步 $t$，它从当前测量状态 $\mathbf{x}_t$ 出发，在一段不断前移的预测时域上重新求解控制问题，只施加第一个控制 $\mathbf{u}_{t|t}^*$，并在第 $t+1$ 步重新规划。本节发展 LQR、iLQR 与前移时域 MPC，说明局部线性反馈何时足够、何时必须做非线性能量注入，以及 MPC 如何为 :numref:`sec_model_based` 中用学习到的神经动力学进行规划铺路。

```{.python .input #optimal-control-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #optimal-control-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 线性二次调节

### 状态空间动力学与二次代价

在控制记号中，连续状态写作 $\mathbf{x}_t \in \mathbb{R}^d$，动作（或控制输入）写作 $\mathbf{u}_t \in \mathbb{R}^m$。强化学习最大化奖励 $r(\mathbf{x}_t, \mathbf{u}_t)$，而最优控制最小化阶段代价 $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$。离散时间线性系统按

$$\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t,$$
:eqlabel:`eq_lqr_dynamics`

演化，其中 $\mathbf{A} \in \mathbb{R}^{d \times d}$ 是状态转移矩阵，$\mathbf{B} \in \mathbb{R}^{d \times m}$ 是控制输入矩阵（即 :numref:`sec_mdl-odes-solvers` 中线性 ODE 的离散时间对应物）。目标状态是原点 $\mathbf{x} = \mathbf{0}$。在 $H$ 步的有限时域上，我们最小化总二次代价

$$J(\mathbf{x}_0, \mathbf{u}_{0:H-1}) = \sum_{t=0}^{H-1} \big(\mathbf{x}_t^\top \mathbf{Q}\mathbf{x}_t + \mathbf{u}_t^\top \mathbf{R}\mathbf{u}_t\big) + \mathbf{x}_H^\top \mathbf{Q}_H \mathbf{x}_H,$$
:eqlabel:`eq_lqr_cost`

其中 $\mathbf{Q} \succeq \mathbf{0}$ 与 $\mathbf{Q}_H \succeq \mathbf{0}$ 是对称半正定的 $d \times d$ 状态代价矩阵，$\mathbf{R} \succ \mathbf{0}$ 是对称正定的 $m \times m$ 控制代价矩阵。要求 $\mathbf{R} \succ \mathbf{0}$ 保证大的控制努力总带有正惩罚，因此对 $\mathbf{u}_t$ 的一步最小化有唯一的有限解。

### 精确的连续动态规划与 Riccati 递归

设 $V_t(\mathbf{x})$ 为从第 $t \in \{0, \ldots, H\}$ 步的状态 $\mathbf{x}$ 出发的最优代价。在终止步 $t = H$，已无控制可用，且 $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$，其中 $\mathbf{P}_H = \mathbf{Q}_H$。从 $t+1$ 向后推到 $t$，贝尔曼 最优方程（:numref:`sec_valueiter`）的有限时域形式表明

$$V_t(\mathbf{x}) = \min_{\mathbf{u} \in \mathbb{R}^m} \Big\{ \mathbf{x}^\top \mathbf{Q}\mathbf{x} + \mathbf{u}^\top \mathbf{R}\mathbf{u} + V_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}) \Big\}.$$
:eqlabel:`eq_lqr_bellman`

假设由后向归纳可得 $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$，其中 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 为对称半正定矩阵。代入 $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$，把括号中的动作价值函数 $Q_t(\mathbf{x}, \mathbf{u})$ 展开成关于 $\mathbf{u}$ 的严格凸二次函数：

$$
\begin{aligned}
Q_t(\mathbf{x}, \mathbf{u}) &= \mathbf{x}^\top(\mathbf{Q} + \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{A})\mathbf{x} + 2\mathbf{u}^\top \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}\mathbf{x} \\
&\quad + \mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})\mathbf{u}.
\end{aligned}
$$

对 $\mathbf{u}$ 求梯度并令其为零，

$$\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0},$$

即得到闭形式的唯一最优控制：

$$\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t, \qquad \mathbf{K}_t = (\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})^{-1} \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}.$$
:eqlabel:`eq_lqr_gain`

把 $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ 代回 $Q_t(\mathbf{x}, \mathbf{u})$ 即可确认 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ 仍是纯二次的，其中 $\mathbf{P}_t$ 服从后向 *离散时间 Riccati 递归*：

$$
\begin{aligned}
\mathbf{P}_t &= \mathbf{Q} + \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{A} \\
&\quad - \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{B}(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})^{-1}\mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}.
\end{aligned}
$$
:eqlabel:`eq_riccati_recursion`

这条递归从 $\mathbf{P}_H = \mathbf{Q}_H$ 出发向后运行一次，且不需要任何状态。此后运行系统便很便宜：每个状态控制器测量 $\mathbf{x}_t$ 并乘以一个存储的增益，如 :numref:`fig_rl_lqr_loop` 所示。

![LQR 闭环。控制器把测量状态 $\mathbf{x}_t$ 乘以增益 $-\mathbf{K}_t$，系统（控制术语中的*对象*）以下一状态响应，而该状态又被依次测量。所有增益都在回路开始前由后向 Riccati 递归算出。](../img/mdl-rl-lqr-loop.svg)
:label:`fig_rl_lqr_loop`

:eqref:`eq_lqr_gain` 与 :eqref:`eq_riccati_recursion` 有三个性质值得强调：

1. **没有维数灾难：** 每个 贝尔曼备份都把对无穷动作空间 $\mathbb{R}^m$ 与所有状态 $\mathbb{R}^d$ 的最小化，替换为对 $\mathbf{P}_{t+1}$ 的 $O(d^3 + m^3)$ 次矩阵运算。
2. **线性反馈增益：** 最优策略 $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ 对状态是线性的，且增益矩阵 $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ 只依赖 $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$，不依赖初始状态 $\mathbf{x}_0$。
3. **确定性等价：** 即使给转移加上零均值独立噪声 $\mathbf{w}_t$（协方差 $\boldsymbol{\Sigma}$），即 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$，交叉项 $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ 也会消失，只给价值函数加上常数 $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$，而最优反馈矩阵 $\mathbf{K}_t$ 保持不变（练习 :exref:`ex_optimal-control-certainty-equivalence`）。

当时域 $H \to \infty$（在标准可控性与可观测性条件下），$\mathbf{P}_t$ 收敛到 *离散代数 Riccati 方程*（DARE）的一个稳态解 $\mathbf{P}_\infty$，而时不变控制器 $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ 使闭环动力学 $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ 稳定，$\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 的每个特征值都严格落在单位圆内：$\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$。

### 双积分器

我们在 :numref:`sec_mdp` 状态增广示例中的车辆上测试 `riccati_lqr`：一个沿直线运动的单位质量，状态 $\mathbf{x}_t = (p_t, v_t)^\top$（位置与速度），控制 $u_t$（加速度），时间步 $\Delta t = 0.1$。由牛顿定律，$p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$，$v_{t+1} = v_t + u_t \Delta t$。我们用 $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ 惩罚位置与速度偏差，并在 $\mathbf{R} = [r_u]$ 中扫描控制努力权重 $r_u \in \{0.01, 0.10, 1.00\}$：

```{.python .input #optimal-control-riccati-lqr}
%%tab pytorch, jax
def riccati_lqr(A, B, Q, R, H=100):
    """Backward Riccati recursion for horizon H; returns (Ps, Ks) from t=0..H."""
    P = Q.copy()
    Ps, Ks = [P], []
    for _ in range(H):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P = Q + A.T @ P @ (A - B @ K)
        Ks.append(K)
        Ps.append(P)
    return Ps[::-1], Ks[::-1]

dt = 0.1
A_di = np.array([[1.0, dt], [0.0, 1.0]])
B_di = np.array([[0.5 * dt**2], [dt]])
Q_di = np.diag([1.0, 0.1])

for ru in (0.01, 0.10, 1.00):
    Ps, Ks = riccati_lqr(A_di, B_di, Q_di, np.array([[ru]]), H=100)
    K_inf, P_inf = Ks[0][0], Ps[0]
    rho = np.abs(np.linalg.eigvals(A_di - B_di @ Ks[0])).max()
    print(f'R={ru:4.2f}  K_inf=[{K_inf[0]:5.3f}, {K_inf[1]:5.3f}]  '
          f'P_00={P_inf[0, 0]:5.2f}  rho(A - B K)={rho:.3f}')
```

我们还可以画出在三种控制努力惩罚下、从 $\mathbf{x}_0 = (1, 0)^\top$ 出发的闭环位置轨迹 $p_t$：

```{.python .input #optimal-control-riccati-plot}
%%tab pytorch, jax
trajs, steps_di = [], np.arange(51) * dt
for ru in (0.01, 0.10, 1.00):
    _, Ks = riccati_lqr(A_di, B_di, Q_di, np.array([[ru]]), H=100)
    x, xs_di = np.array([1.0, 0.0]), [1.0]
    for _ in range(50):
        x = (A_di - B_di @ Ks[0]) @ x
        xs_di.append(x[0])
    trajs.append(xs_di)
d2l.plot(steps_di, trajs, 'time (s)', 'position $p_t$',
         legend=['R = 0.01', 'R = 0.10', 'R = 1.00'], figsize=(5, 3))
```

考察稳态反馈律 $u_t^* = -k_p p_t - k_v v_t$ 的两个分量：动态规划自动导出了一个*比例-微分*（PD）控制器，以增益 $k_p$ 抵抗位置误差 $p_t$，以增益 $k_v$ 阻尼速度 $v_t$。当控制努力便宜（$R = 0.01$）时，LQR 选择激进增益 $\mathbf{K}_\infty = [7.613, 4.585]$，以每步 $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ 的速率收缩状态范数；当控制努力昂贵（$R = 1.00$）时，它使用温和的加速度 $\mathbf{K}_\infty = [0.930, 1.395]$，收缩速率 $\rho = 0.930$，累计代价 $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ 更高（$P_{00} = 15.00$ 对 $6.02$）。

## 在平衡点附近线性化非线性系统

### `Pendulum-v1` 的解析线性化

现在考虑一个将陪伴我们走完本章其余部分与 :numref:`chap_deep_rl` 的物理基准：倒立摆（`Pendulum-v1`）。一根质量 $m = 1$、长度 $l = 1$ 的刚性杆，一端铰接于重力 $g = 10$ 之下，由有界电机转矩 $u_t \in [-2, 2]$ 驱动。其连续状态为 $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$，其中 $\vartheta_t$ 是相对竖直方向测得的角度（$\vartheta = 0$ 为竖直，$\vartheta = \pi$ 为竖直向下），$\dot\vartheta_t \in [-8, 8]$ 是角速度。因为水平位置（$\vartheta = \pi/2$）处的峰值重力矩为 $mgl/2 = 5 > 2$，电机是*欠驱动*的：它无法一次推动就把杆从底部举到顶部。在一个仿真步 $\Delta t = 0.05\text{ s}$ 上，半隐式欧拉转移 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ 为

$$
\begin{aligned}
\dot\vartheta_{t+1} &= \dot\vartheta_t + \Big(\frac{3g}{2l}\sin\vartheta_t + \frac{3}{ml^2}u_t\Big)\Delta t, \\
\vartheta_{t+1} &= \vartheta_t + \dot\vartheta_{t+1}\Delta t,
\end{aligned}
$$
:eqlabel:`eq_pendulum_discrete`

其中角速度被裁剪到 $[-8, 8]$。每步承担二次阶段代价 $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$（$\vartheta_t$ 折绕到 $[-\pi, \pi]$，对应 $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ 与 $\mathbf{R} = [[0.001]]$），或等价地发出奖励 $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$。标准基准回合运行 $200$ 步（$10\text{ s}$）：不受控的摆得分约在 $-1{,}200$ 到 $-1{,}500$ 之间，而一个把杆荡起并竖直保持的控制器，在基准的随机起始状态下平均约 $-200$ 或更好。这里我们直接用已知的运动方程 :eqref:`eq_pendulum_discrete` 做规划；当智能体必须在不了解物理的情况下行动或学习动力学模型时，:numref:`sec_deeprl`、:numref:`sec_sac` 与 :numref:`sec_model_based` 将回到这个完全相同的摆基准。

竖直姿态 $\mathbf{x}^* = (0, 0)^\top$ 配零转矩 $u^* = 0$ 是一个不动点，$f(\mathbf{x}^*, u^*) = \mathbf{x}^*$。在任何参考对 $(\bar{\mathbf{x}}, \bar{u})$ 附近，一阶泰勒展开用偏差 $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ 与 $\delta u_t = u_t - \bar{u}$ 把非线性转移近似为局部线性模型：

$$
\begin{aligned}
f(\mathbf{x}_t, u_t) - f(\bar{\mathbf{x}}, \bar{u}) &\approx \mathbf{A}(\bar{\mathbf{x}}, \bar{u})\,\delta\mathbf{x}_t + \mathbf{B}(\bar{\mathbf{x}}, \bar{u})\,\delta u_t, \\
\mathbf{A} &= \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}, \bar{u}), \qquad \mathbf{B} = \frac{\partial f}{\partial u}(\bar{\mathbf{x}}, \bar{u}).
\end{aligned}
$$
:eqlabel:`eq_local_linearization`

对 :eqref:`eq_pendulum_discrete` 关于 $(\vartheta_t, \dot\vartheta_t)$ 与 $u_t$ 求导，得到 $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ 与 $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$：

```{.python .input #optimal-control-upright-lqr}
%%tab pytorch, jax
def pendulum_jacobians(th, dt=0.05, g=10.0):
    """Exact Jacobians (A, B) of Pendulum-v1 at angle th."""
    dthdot_dth = 1.5 * g * np.cos(th) * dt
    dthdot_du = 3.0 * dt
    A = np.array([[1.0 + dthdot_dth * dt, dt], [dthdot_dth, 1.0]])
    B = np.array([[dthdot_du * dt], [dthdot_du]])
    return A, B

A_p, B_p = pendulum_jacobians(0.0)
Q_p, R_p = np.diag([1.0, 0.1]), np.array([[0.001]])
Ps_p, Ks_p = riccati_lqr(A_p, B_p, Q_p, R_p, H=200)
K_lqr = Ks_p[0][0]
eigs_open = np.linalg.eigvals(A_p).real
eigs_closed = np.linalg.eigvals(A_p - B_p @ Ks_p[0]).real
print(f'A at upright:\n{A_p}')
print(f'open-loop eigenvalues:   {eigs_open[0]:.4f}, {eigs_open[1]:.4f}')
print(f'LQR gain K_inf:          [{K_lqr[0]:.3f}, {K_lqr[1]:.3f}]')
print(f'closed-loop eigenvalues: {eigs_closed[0]:.4f}, {eigs_closed[1]:.4f}')
```

在竖直不动点，开环 Jacobian $\mathbf{A}$ 有一个不稳定特征值 $\lambda_1 = 1.2133 > 1$：任何小倾角都以每步超过 $21\%$ 的速率指数增长，正如 :numref:`sec_mdl-odes-solvers` 的相图所示。用 `Pendulum-v1` 的代价矩阵 $\mathbf{Q} = \textrm{diag}(1, 0.1)$ 与 $\mathbf{R} = [[0.001]]$ 求解 Riccati 递归，得到反馈增益 $\mathbf{K}_\infty = [19.693, 5.263]$，它把两个闭环特征值都拉进单位圆内（$\lambda_1 = 0.8537, \lambda_2 = 0.2467$）。

### 转矩饱和与吸引盆地

当电机转矩被裁剪到 $[-2, 2]$ 时，这个线性控制器能在离顶部多远的地方接住摆？把摆往下拉的重力矩是 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$，而电机至多提供 $|u| = 2$。一旦 $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$（$23.6^\circ$），重力便超过电机的峰值保持转矩。我们在五个静止起始角 $\vartheta_0$ 上，对完整的非线性摆测试裁剪后的 LQR 策略 $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$：

```{.python .input #optimal-control-lqr-basin}
%%tab pytorch, jax
def wrap(th):
    return ((th + np.pi) % (2 * np.pi)) - np.pi

def pendulum_step(x, u, dt=0.05, g=10.0):
    """One step of nonlinear Pendulum-v1 dynamics in (theta, thetadot)."""
    th, thdot = x
    u_c = float(np.clip(u, -2.0, 2.0))
    newthdot = float(np.clip(thdot + (1.5 * g * np.sin(th) + 3.0 * u_c) * dt,
                             -8.0, 8.0))
    newth = th + newthdot * dt
    cost = wrap(th)**2 + 0.1 * thdot**2 + 0.001 * u_c**2
    return np.array([newth, newthdot]), cost

for th0 in (0.20, 0.40, 0.50, 0.60, np.pi):
    x, total_cost = np.array([th0, 0.0]), 0.0
    for _ in range(200):
        u = -(K_lqr[0] * wrap(x[0]) + K_lqr[1] * x[1])
        x, c = pendulum_step(x, u)
        total_cost += c
    print(f'th0={th0:4.2f} rad: 200-step return={-total_cost:8.2f}, '
          f'final theta={wrap(x[0]):+6.3f} rad')
```

在静态保持阈值之内（$\vartheta_0 = 0.20$ 与 $0.40\text{ rad}$），线性 LQR 把摆径直带到竖直（$\vartheta_{200} = 0.000$），代价接近零（回报 $-0.32$ 与 $-2.97$）。刚越过该阈值（$\vartheta_0 = 0.50\text{ rad}$）时，全负转矩 $u = -2$ 无法阻止下坠，200 步后杆仍在底部附近摆动（回报 $-770.94$）。越过阈值后，结果对 $\vartheta_0$ 不再单调。从 $0.60\text{ rad}$ 出发，杆同样坠落，但在多荡几圈之后恰好以足够慢的速度回升，让裁剪后的控制器接住了它（回报 $-546.37$）。这是运气，不是控制。从底部（$\vartheta_0 = \pi$）出发，线性控制器只得 $-1471.86$，永远到不了顶部。因为电机欠驱动（$u_{\max} = 2 < 5$），从 $\vartheta_0 = \pi$ 荡起需要*能量注入*：朝一个方向推，在摆荡回穿过底部时反转转矩以积累动能与势能，直到杆爬进顶部的捕获盆地，才切换到竖直稳定。

## 用迭代 LQR 做非线性轨迹优化

### 沿轨迹线性化

在 $(\mathbf{0}, 0)$ 处的单一线性化，对从 $\vartheta_0 = \pi$ 荡过来时的非线性 sin$(\vartheta)$ 曲率一无所知。*迭代线性二次调节*（iLQR） :cite:`Li.Todorov.2004` 是微分动态规划 :cite:`Mayne.1966` 的 Gauss–Newton 变体，它改为围绕整条名义轨迹线性化。

为了在不产生硬裁剪折点的前提下平滑地施加转矩界 $u_t \in [-2, 2]$，我们用无约束控制变量 $v_t \in \mathbb{R}$ 参数化 $u_t = 2\tanh(v_t)$。给定任何名义控制序列 $\bar{v}_{0:H-1}$ 及其在真实非线性动力学 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ 下的前向展开 $\bar{\mathbf{x}}_{0:H}$（不含速度裁剪，下面的荡起永远不会触及它），iLQR 的每次迭代执行两次扫描：

1. **沿 $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$ 的后向 Riccati 扫描：** 在每一步 $t = H-1, \ldots, 0$，计算局部 Jacobian $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ 与 $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$，并由阶段代价梯度 $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$、Hessian $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$ 以及下一步的价值梯度 $\mathbf{v}_{\mathbf{x},t+1}$ 和 Hessian $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$，构造动作价值扰动 $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ 的二阶泰勒近似：

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   其中 $\mu > 0$ 是 Levenberg–Marquardt 阻尼项。对 $\delta v_t$ 最小化给出开环前馈步 $k_t = -q_{v,t}/q_{vv,t}$ 与局部线性反馈增益 $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$。
2. **带回溯线搜索的前向展开：** 由于线性模型只在 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 附近准确，我们以步长 $\alpha \in \{1, 1/2, 1/4, \ldots\}$ 展开*真实非线性动力学*，

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   并接受第一个使真实非线性轨迹代价下降的 $\alpha$。

轨迹代价的一个设计细节很有启发。为从 $\vartheta_0 = \pi$ 注入能量，摆必须先荡到另一侧的 $\vartheta > \pi$，再甩回 $\vartheta = 0$。若在每个早期步 $t$ 上都施加重的二次惩罚 $\vartheta_t^2$，局部梯度方法会拒绝远离 $0$ 的荡动，因为后摆期间 $\vartheta_t^2$ 在增大。在荡动阶段轻加状态代价（$t < H - 20$ 时 $q_{\textrm{run}} = 0.02$）、在最终捕获窗口重加（$t \geq H - 20$ 时 $q_T = 100$），iLQR 就能用早期步注入能量、用最后几步把杆锁定在 $(\vartheta, \dot\vartheta) = (0, 0)$：

```{.python .input #optimal-control-ilqr-swingup}
%%tab pytorch, jax
def step_tanh(x, v, dt=0.05, g=10.0):
    """Nonlinear step and analytical Jacobians (A_t, B_t) for u = 2 tanh(v)."""
    th, thdot = x[0], x[1]
    th_v = np.tanh(v)
    u = 2.0 * th_v
    du_dv = 2.0 * (1.0 - th_v**2)
    newthdot = thdot + (1.5 * g * np.sin(th) + 3.0 * u) * dt
    newth = th + newthdot * dt
    dthdot_dth = 1.5 * g * np.cos(th) * dt
    dthdot_dv = 3.0 * dt * du_dv
    A = np.array([[1.0 + dthdot_dth * dt, dt], [dthdot_dth, 1.0]])
    B = np.array([[dthdot_dv * dt], [dthdot_dv]])
    return np.array([newth, newthdot]), A, B, u

def ilqr_swingup(x0, H=80, iters=35, q_run=0.02, r_v=0.02, q_T=100.0,
                 vs_init=None):
    """iLQR trajectory optimization from x0 over horizon H."""
    vs = (np.array(vs_init, dtype=float) if vs_init is not None
          else np.array([0.2 if t < 15 else 0.0 for t in range(H)]))
    Q_base = np.diag([1.0, 0.1])
    for _ in range(iters):
        xs, As, Bs, us, cost = [np.array(x0, dtype=float)], [], [], [], 0.0
        for t in range(H):
            x_next, A, B, u = step_tanh(xs[-1], vs[t])
            As.append(A); Bs.append(B); us.append(u)
            w = q_T if t >= H - 20 else q_run
            cost += w * (xs[-1] @ Q_base @ xs[-1]) + r_v * vs[t]**2
            xs.append(x_next)
        cost += q_T * (xs[-1] @ Q_base @ xs[-1])

        Vx = 2.0 * q_T * (Q_base @ xs[-1])
        Vxx = 2.0 * q_T * Q_base
        ks, Ks = np.zeros(H), np.zeros((H, 2))
        for t in range(H - 1, -1, -1):
            w = q_T if t >= H - 20 else q_run
            A, B = As[t], Bs[t]
            Qx = 2.0 * w * (Q_base @ xs[t]) + A.T @ Vx
            Qv = 2.0 * r_v * vs[t] + (B.T @ Vx).item()
            Qxx = 2.0 * w * Q_base + A.T @ Vxx @ A
            Qvv = 2.0 * r_v + 1e-2 + (B.T @ Vxx @ B).item()
            Qvx = (B.T @ Vxx @ A).ravel()
            ks[t], Ks[t] = -Qv / Qvv, -Qvx / Qvv
            Vx = Qx + Qvx * ks[t]
            Vxx = Qxx + np.outer(Qvx, Ks[t])

        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            x_new, vs_new, c_new = np.array(x0, dtype=float), np.zeros(H), 0.0
            for t in range(H):
                v_t = vs[t] + alpha * ks[t] + Ks[t] @ (x_new - xs[t])
                vs_new[t] = v_t
                w = q_T if t >= H - 20 else q_run
                c_new += w * (x_new @ Q_base @ x_new) + r_v * v_t**2
                x_new, _, _, _ = step_tanh(x_new, v_t)
            c_new += q_T * (x_new @ Q_base @ x_new)
            if c_new < cost:
                vs = vs_new
                break
    return np.array(xs), np.array(us), vs, Ks, cost

xs_nom, us_nom, vs_nom, Ks_nom, _ = ilqr_swingup([np.pi, 0.0], H=80, iters=35)
for t in range(0, 81, 10):
    u_t = us_nom[t] if t < 80 else 0.0
    print(f't={t:2d}  theta={xs_nom[t, 0]:7.4f}  '
          f'thetadot={xs_nom[t, 1]:7.4f}  u={u_t:+6.3f}')
d2l.plot(np.arange(80) * 0.05, [xs_nom[:-1, 0], xs_nom[:-1, 1], us_nom],
         'time (s)', 'angle / velocity / torque',
         legend=[r'angle $\vartheta_t$', r'velocity $\dot{\vartheta}_t$',
                 r'torque $u_t$'], figsize=(5.5, 3.2))
```

看看 iLQR 在 35 次迭代中从底部 $(\pi, 0)$ 发现的轨迹：

- **第 0 到 10 步（初始后摆）：** 它向左推（$u_0 = -1.782$）到 $\vartheta_{10} = 2.652\text{ rad}$。
- **第 10 到 30 步（能量注入）：** 它反转转矩（$u_{10} = +0.965 \to u_{20} = +1.681$），驱使摆穿过底部到达另一侧的 $\vartheta_{30} = 4.038\text{ rad}$，以储存重力势能。
- **第 30 到 60 步（甩与接）：** 它再次反转转矩（$u_{30} = -1.807 \to u_{40} = -1.832$），以高达 $5.7\text{ rad/s}$ 的速度穿过底部，并在爬过水平位置（$\vartheta_{40} = 1.567\text{ rad}$）时仍以 $\dot\vartheta_{40} = -4.440\text{ rad/s}$ 运动，随后进入竖直捕获盆地（$\vartheta_{50} = 0.375\text{ rad}$），平滑制动到顶部静止（$\vartheta_{60} = 0.0009\text{ rad}$，$\vartheta_{80} = 0.0001\text{ rad}$，$u_{80} = 0.000$）。

这条计划是一个局部最优，我们不应把它误当作最佳荡起。每次 iLQR 迭代都在改进它接手的轨迹，因此结果依赖于初始控制序列。`ilqr_swingup` 从前 15 步的一个小推（$\bar{v}_t = 0.2$）以及之后什么都不做出发，并使用固定阻尼 $\mu$。这一推至关重要：从 $\bar{v} = 0$ 出发，同样 35 次迭代并不能把杆带到顶部静止。对初始猜测的依赖将在下文再次出现，届时它决定控制器能否从一次撞击中恢复。

## 前移时域模型预测控制

### 开环计划、局部反馈管与在线重新规划

最优轨迹 $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ 还不是一个鲁棒的控制器。我们可以用三种方式执行计划：

1. **开环执行：** 无视实际状态 $\mathbf{x}_t$，盲施加预定序列 $\bar{u}_t$。由于竖直姿态是不稳定鞍点，哪怕一个小扰动或数值漂移也会把轨迹推离航线。
2. **时变 LQR（TV-LQR）跟踪：** 使用 iLQR 最后一次后向扫描中算出的局部反馈矩阵 $\mathbf{K}_t$，施加 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$。这以零在线规划成本为名义轨迹围出一条局部线性反馈管，但一旦强撞击把 $\mathbf{x}_t$ 推出管外、进入需要全新荡起泵入的区域，它就会失败。
3. **前移时域模型预测控制（MPC）：** 在每个时间步 $t$，观测真实状态 $\mathbf{x}_t$，从 $\mathbf{x}_t$ 出发在一段预测窗口上重新求解有限时域控制问题（以上一步的计划平移一步做热启动），只施加*第一个控制* $u_{t|t}^*$，并在 $t+1$ 重复 :cite:`Rawlings.Mayne.Diehl.2017`。

我们的 `mpc_action` 敲定了第三种方案的两个细节。第一个是窗口长度。平移后的计划比前一计划短一步，所以窗口从名义计划的 80 步起步并随之缩短。一旦只剩 `H_min` $= 25$ 步，计划就用零填充，窗口按该长度前移。第二个细节是热启动失败时怎么办。由于 iLQR 是局部方法，热启动的计划即便其轨迹不再通向顶部，也仍停留在旧轨迹附近。如果重新优化的计划末端离竖直超过 $0.2\text{ rad}$，`mpc_action` 就丢弃它，并按 `ilqr_swingup` 默认使用的初始推，在 `H_mpc` $= 60$ 步（$3\text{ s}$）上规划一次全新的荡起。

我们在 $T = 120$ 步内、从 $\mathbf{x}_0 = (\pi, 0)$ 出发比较这三种控制器，此时外部角速度冲量 $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ 在第 $t = 45$ 步击中摆，恰在它爬过水平位置、朝竖直捕获盆地前进之际：

```{.python .input #optimal-control-mpc-comparison}
%%tab pytorch, jax
T = 120
xs_pad = np.vstack([xs_nom, np.zeros((T - 80, 2))])
vs_pad = np.concatenate([vs_nom, np.zeros(T - 80)])
us_pad = np.concatenate([us_nom, np.zeros(T - 80)])
Ks_pad = np.vstack([Ks_nom, np.tile(Ks_nom[-1], (T - 80, 1))])

def mpc_action(x, vs_warm, H_mpc=60, H_min=25):
    """One MPC step: re-optimize the shifted plan (at least H_min steps) from x;
    if it no longer ends at the top, plan afresh over H_mpc steps."""
    H = max(H_min, len(vs_warm))
    warm = np.concatenate([vs_warm, np.zeros(H)])[:H]
    xs_w, us_w, vs_w, _, _ = ilqr_swingup(x, H=H, iters=18, vs_init=warm)
    if abs(xs_w[-1, 0]) > 0.2:   # warm plan missed the top: re-seed
        _, us_s, vs_s, _, _ = ilqr_swingup(x, H=H_mpc, iters=25)
        return us_s[0], vs_s[0], vs_s[1:]
    return us_w[0], vs_w[0], vs_w[1:]

for impulse in (0.0, 0.5, 2.2):
    x_ol, x_tv, x_mpc = [np.array([np.pi, 0.0]) for _ in range(3)]
    ret_ol = ret_tv = ret_mpc = 0.0
    th_ol, th_tv, th_mpc = [], [], []
    vs_warm = vs_nom.copy()
    for t in range(T):
        if t == 45:
            for x in (x_ol, x_tv, x_mpc):
                x[1] += impulse
        th_ol.append(wrap(x_ol[0]))
        th_tv.append(wrap(x_tv[0]))
        th_mpc.append(wrap(x_mpc[0]))
        # 1. Open-loop
        ret_ol -= wrap(x_ol[0])**2 + 0.1 * x_ol[1]**2 + 0.001 * us_pad[t]**2
        x_ol, _, _, _ = step_tanh(x_ol, vs_pad[t])
        # 2. Time-varying LQR tracking
        v_tv = vs_pad[t] + Ks_pad[t] @ (x_tv - xs_pad[t])
        u_tv = 2.0 * np.tanh(v_tv)
        ret_tv -= wrap(x_tv[0])**2 + 0.1 * x_tv[1]**2 + 0.001 * u_tv**2
        x_tv, _, _, _ = step_tanh(x_tv, v_tv)
        # 3. Receding-horizon MPC
        u_m, v_m, vs_warm = mpc_action(x_mpc, vs_warm)
        ret_mpc -= wrap(x_mpc[0])**2 + 0.1 * x_mpc[1]**2 + 0.001 * u_m**2
        x_mpc, _, _, _ = step_tanh(x_mpc, v_m)
    print(f'impulse={impulse:+.1f} rad/s at t=45:')
    print(f'  Open-loop:  final theta={wrap(x_ol[0]):+6.3f}, return={ret_ol:6.1f}')
    print(f'  TV-LQR:     final theta={wrap(x_tv[0]):+6.3f}, return={ret_tv:6.1f}')
    print(f'  MPC (iLQR): final theta={wrap(x_mpc[0]):+6.3f}, return={ret_mpc:6.1f}')
d2l.plot(np.arange(T) * 0.05, [th_ol, th_tv, th_mpc],
         'time (s)', r'wrapped angle $\vartheta_t$ (rad)',
         legend=['Open-loop', 'TV-LQR', 'MPC (iLQR)'], figsize=(5.5, 3.2))
```

:numref:`fig_rl_optimal_control` 把本节的三个阶段并排放在一起：竖直平衡点附近的局部 LQR 价值等高线与转矩饱和边界，$(\vartheta, \dot\vartheta)$ 相平面中的 iLQR 能量注入轨迹，以及在 $t = 45$ 处强冲量 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 下的扰动抑制轨迹。

![从局部 LQR 到前移时域 MPC 的最优控制。(a) 竖直 LQR 代价等高线 $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ 与静态保持边界 $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$（点线）：从 $\vartheta_0 = 0.40\text{ rad}$ 出发收敛到原点（蓝色），而 $\vartheta_0 = 0.50\text{ rad}$ 使电机转矩饱和 $|u| \leq 2$ 并坠落（橙色虚线）。(b) $(\vartheta, \dot\vartheta)$ 相平面中的 80 步 iLQR 荡起轨迹，从 $(\pi, 0)$ 注入能量到 $\vartheta_{30} = 4.04\text{ rad}$，再甩过底部到达竖直平衡点 $(0, 0)$。(c) 冲量 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 在 $t = 45$（$2.25\text{ s}$，竖直点线）击中时的折绕角 $\vartheta_t$：开环与 TV-LQR 失败，而前移时域 MPC 规划一次新的荡起并回到 $\vartheta = 0$。](../img/mdl-rl-optimal-control.svg)
:label:`fig_rl_optimal_control`

在我们的摆基准上，三个扰动水平干净地把三种控制器区分开来：

- **无扰动（$\Delta\dot\vartheta = 0.0$）：** 三种控制器都把摆荡起，120 步内回报介于 $-332$ 到 $-334$ 之间。这些低于基准引用的 $-200$，原因有二。我们从底部这一最差状态出发，而基准是对随机起点取平均。而且 iLQR 最小化的是它自己的轨迹代价（荡动期间状态权重很轻），而不是为回报打分的摆奖励。在 $t=80$ 之后的最后 40 步，开环开始在不稳定鞍点漂移到 $\vartheta_{120} = +0.075\text{ rad}$，而 TV-LQR 与 MPC 保持 $\vartheta_{120} = 0.000\text{ rad}$。
- **中等扰动（$\Delta\dot\vartheta = +0.5\text{ rad/s}$）：** 开环执行被撞离预定计划，坠回下方，终至 $\vartheta_{120} = -2.939\text{ rad}$（回报 $-502.3$）。TV-LQR（$\vartheta_{120} = -0.001\text{ rad}$，回报 $-333.9$）与 MPC（$\vartheta_{120} = +0.000\text{ rad}$，回报 $-331.7$）都吸收了这记冲击并把杆竖直锁住。
- **强扰动（$\Delta\dot\vartheta = +2.2\text{ rad/s}$）：** 撞击截停了向上爬升，把摆送回底部方向下坠。TV-LQR 围绕旧名义轨迹的线性反馈使其转矩饱和并失败（$\vartheta_{120} = +1.959\text{ rad}$，回报 $-797.9$），因为恢复需要一次新的荡起泵入，而旧轨迹的线性邻域里并不存在。MPC 把摆恢复到竖直平衡点（$\vartheta_{120} = 0.000\text{ rad}$，回报 $-558.2$），这要归功于重播种规则。在撞击那一步，热启动的计划错过顶部，于是 `mpc_action` 从扰动后状态规划一次全新的荡起并从那里跟随执行。只靠热启动重新规划无法恢复，因为热启动的计划仍停留在旧轨迹附近。

### 从经典控制到强化学习

:numref:`tab_control_vs_rl` 汇总了经典最优控制与强化学习之间的对照词典，并展示本章与 :numref:`chap_deep_rl` 的后续各节如何逐一放宽 LQR 与 iLQR 的假设：

:经典最优控制与强化学习之间的桥梁。
:label:`tab_control_vs_rl`

| 概念 | 经典最优控制 | 强化学习 |
|:--|:---|:---|
| 变量 | 状态 $\mathbf{x}_t \in \mathbb{R}^d$，控制 $\mathbf{u}_t \in \mathbb{R}^m$ | 状态 $s_t \in \mathcal{S}$，动作 $a_t \in \mathcal{A}$ |
| 目标 | 最小化累计代价 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | 最大化折扣回报的期望 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |
| 价值函数 | 代价 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$（LQR） | 状态价值 $V^\pi(s)$ 或动作价值 $Q^\pi(s, a)$ |
| 贝尔曼备份 | Riccati 递归 :eqref:`eq_riccati_recursion` | 贝尔曼期望 / 最优算子（:numref:`sec_valueiter`） |
| 已知非线性物理 $f$ | 基于梯度的轨迹优化（iLQR / DDP）+ MPC | 树搜索或基于采样的 MPC（:numref:`sec_model_based`） |
| 未知动力学、学习 $\hat{f}_\phi$ | 系统辨识 + 确定性等价 MPC | 基于模型的 RL，随机射击 / CEM（:numref:`sec_model_based`） |
| 未知动力学、无模型 | 无模型自适应控制 | 策略梯度（:numref:`sec_policygradient`、:numref:`sec_deeprl`）、PPO（:numref:`sec_ppo`）、DQN（:numref:`sec_dqn`）、SAC（:numref:`sec_sac`） |

当动力学 $f$ 未知、且必须在不拟合转移模型的情况下行动时，我们无法计算后向 Riccati 扫描所需的 Jacobian $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ 与 $\mathbf{B}_t = \partial f/\partial \mathbf{u}$。:numref:`sec_policygradient` 说明随机策略 $\pi_\theta(a \mid s)$ 如何通过对自身采样动作的对数概率求导来绕过这些未知导数。

## 小结

对线性动力学 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ 与二次代价 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$，贝尔曼 的后向动态规划在连续空间中有精确的闭式解：代价是二次的，$V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$，其中 $\mathbf{P}_t$ 服从后向 Riccati 递归，最优策略是线性反馈控制器 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$（LQR）。通过解析 Jacobian 在不稳定不动点附近线性化非线性系统，能在执行器受限的捕获盆地内稳定状态，但在需要欠驱动荡起泵入的盆地之外则失败。迭代 LQR（iLQR）围绕名义轨迹反复线性化动力学、二次化代价，通过后向 Riccati 扫描与前向非线性展开发现多阶段的能量注入轨迹。执行开环计划在扰动下会失败，围绕固定轨迹的时变 LQR 反馈只能应对小扰动；前移时域模型预测控制（MPC）在每一步从当前状态重新求解有限时域问题，即使大扰动迫使产生全新轨迹也能恢复。

## 练习

1. **Riccati 备份中的配平方。** 记 $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$，$\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$。
    1. 通过展开乘积证明，对每个 $\mathbf{x} \in \mathbb{R}^d$ 与 $\mathbf{u} \in \mathbb{R}^m$，

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       其中 $\mathbf{P}_t$ 由 :eqref:`eq_riccati_recursion` 给出。
    1. 利用 $\mathbf{R} \succ \mathbf{0}$ 与 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 推出 $\mathbf{S}_{t+1} \succ \mathbf{0}$、$\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ 是 $Q_t(\mathbf{x}, \mathbf{u})$ 的唯一全局极小点，以及 $\mathbf{P}_t \succeq \mathbf{0}$。
    1. 验证 Joseph 稳定形式

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       并解释为什么右端每一项都显然半正定，即便把 $\mathbf{K}_t$ 替换为任意反馈矩阵 $\mathbf{K}$。

1. **加性高斯噪声下的确定性等价。** 假设线性动力学 :eqref:`eq_lqr_dynamics` 被独立零均值噪声向量 $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ 扰动，其协方差为 $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$，即 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$。
    1. 用后向归纳证明最优代价为 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$，其中 $\mathbf{P}_t$ 服从与确定性情形完全相同的 Riccati 递归 :eqref:`eq_riccati_recursion`，而 $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$。
    1. 推出最优反馈策略 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ 不依赖噪声协方差 $\boldsymbol{\Sigma}$。若噪声是乘性的，$\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$，这个确定性等价性质会在哪里失效？
   :exlabel:`ex_optimal-control-certainty-equivalence`

1. [code] **可控性与无限时域极限。** 若具有 $d$ 个状态的线性系统 $(\mathbf{A}, \mathbf{B})$ 的可控性矩阵 $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ 满足满行秩 $d$，则称其为*可控的*。
    1. 证明从 $\mathbf{x}_0 = \mathbf{0}$ 出发，$d$ 步后到达的状态等于 $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$，因此 $\mathcal{C}$ 的满行秩是在 $d$ 步内到达 $\mathbb{R}^d$ 中每个目标状态的充要条件。
    1. 计算双积分器 $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ 与线性化竖直摆 $(\mathbf{A}_p, \mathbf{B}_p)$ 的 $\textrm{rank}(\mathcal{C})$ 与 $\det(\mathcal{C})$。
    1. 在解耦不稳定系统 $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$ 的第一坐标上设 $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$，并对 $H \in \{10, 50, 100\}$ 运行 `riccati_lqr`。当 $H \to \infty$ 时 $\mathbf{P}_0$ 的哪个元素发散，为什么？

1. [code] **能量整形 vs. 轨迹优化。** 经典非线性控制常通过控制总机械能 $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$ 把摆荡起，它在竖直静止平衡点 $(\vartheta=0, \dot\vartheta=0)$ 处等于 $E^* = \frac{1}{2}mgl = 5$，在底部 $(\vartheta=\pi, \dot\vartheta=0)$ 处等于 $-5$ :cite:`Tedrake.2023`。
    1. 证明沿连续时间无摩擦轨迹（$\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$），能量的时间变化率为 $\dot E = u\dot\vartheta$，因此施加转矩 $u = -k_E (E - E^*)\dot\vartheta$（$k_E > 0$）时，只要 $\dot\vartheta \neq 0$ 就会使 $(E - E^*)^2$ 单调下降。
    1. 在 `pendulum_step` 上实现一个混合控制器：当 $|\textrm{wrap}(\vartheta)| > 0.35$ 时施加裁剪后的能量注入 $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$（带一个很小的初始踢 $u_0 = 2$），一旦 $|\textrm{wrap}(\vartheta)| \leq 0.35$ 就切换到竖直 LQR 控制器 $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$。比较它与 iLQR 从 $(\pi, 0)$ 出发的 200 步回报。

1. [code] **MPC 中的时域长度与终端代价。** `mpc_action` 在至少 `H_min` $= 25$ 步上重新优化平移计划，并在该计划错过顶部时，在 `H_mpc` $= 60$ 步（$3\text{ s}$）上规划一次全新荡起。
    1. 用 `H_mpc` $\in \{15, 25, 40, 60\}$ 重复本节 $\Delta\dot\vartheta = +2.2$ 的实验。对哪些时域 MPC 能把摆带回顶部？把这些时域与名义荡起到达顶部所需的步数比较，并解释为什么短时域会把规划器困在底部附近。
    1. 把 `ilqr_swingup` 中的终端代价矩阵 $q_T \mathbf{Q}_{\textrm{base}}$ 替换为 `riccati_lqr` 在竖直平衡点处算出的无限时域 DARE 矩阵 $\mathbf{P}_\infty$。证明对已在竖直盆地内的初始状态（$|\vartheta_0| \leq 0.35$），带终端代价 $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ 的前移时域 LQR 控制器即使在预测只有一步 $H = 1$ 时，也会产生*精确的*无限时域最优控制 $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$。

1. **庞特里亚金协态与价值梯度。** 设 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 为光滑确定性系统，$J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$。为约束 $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$ 引入拉格朗日乘子（称为*协态*或*伴随*）$\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$。
    1. 对 $\mathbf{x}_t$ 与 $\mathbf{u}_t$ 求拉格朗日函数 $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ 的导数，推出后向伴随方程

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       以及梯度 $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`。
    1. 把后向伴随递归与 `ilqr_swingup` 后向扫描中的一阶向量 $\mathbf{v}_{\mathbf{x},t}$ 与 $q_{v,t}$ 比较（并与 :numref:`sec_bptt` 中的随时间反向传播比较）。iLQR 的二阶 Hessian 递归 $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ 在一阶随时间反向传播之外增加了什么？

[Discussions](https://d2l.discourse.group/t/36887)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.6]{.kicker}

最优控制、LQR 与模型预测控制<br>**线性二次调节 · 后向 Riccati 递归 · 局部线性化 · 迭代 LQR · 前移时域 MPC**
:::
:::

::: {.slide title="连续状态空间与 贝尔曼之诅咒"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **维数灾难：** 把 $d$ 个状态坐标各离散成 $100$ 个区间需要 $100^d$ 个网格单元（对 $d = 14$ 的七关节机械臂即 $10^{28}$）。
- **Kalman 的代数洞见（1960）：** 线性动力学与二次阶段代价使精确的二次价值函数 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 得以保持，其中只有 $d(d+1)/2$ 个独立矩阵元素。
:::

::: {.col .fig .big}
@fig:ch14-rl-grid-vs-quadratic
:::
:::
:::

::: {.slide title="线性二次调节器（LQR）问题"}
[线性动力学与二次代价]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$$
$$J = \sum_{t=0}^{H-1}\big(\mathbf{x}_t^\top\mathbf{Q}\mathbf{x}_t + \mathbf{u}_t^\top\mathbf{R}\mathbf{u}_t\big) + \mathbf{x}_H^\top\mathbf{Q}_H\mathbf{x}_H$$

- **动力学与惩罚：** $\mathbf{A}, \mathbf{B}$ 支配状态演化；$\mathbf{Q} \succeq \mathbf{0}$ 惩罚状态误差，$\mathbf{R} \succ \mathbf{0}$ 严格惩罚控制努力。
:::

::: {.col .fig}
@fig:ch14-rl-lqr-loop
:::
:::
:::

::: {.slide title="精确的连续动态规划"}
[展开 贝尔曼备份]{.kicker}

假设由 $t = H$（$\mathbf{P}_H = \mathbf{Q}_H$）出发的后向归纳可知第 $t+1$ 步的代价是二次的，$V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$，则 贝尔曼最优方程变为：

$$V_t(\mathbf{x}) = \min_{\mathbf{u} \in \mathbb{R}^m} \Big\{\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u} + (\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u})\Big\}$$

- **关于 $\mathbf{u}$ 严格凸的二次函数：** 展开动作价值括号 $Q_t(\mathbf{x}, \mathbf{u})$，聚合成 $\mathbf{x}$ 的二次项、交叉项 $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$ 以及二次控制项 $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$。
- **一阶最优性：** 令 $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$，即以闭式解析求解备份。
:::

::: {.slide title="后向 Riccati 递归与增益矩阵"}
[闭式线性状态反馈]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{K}_t = (\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$$
$$\mathbf{P}_t = \mathbf{Q} + \mathbf{A}^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t)$$

- **三个结构性性质：**（1）每步 $O(d^3 + m^3)$；（2）$\mathbf{K}_t$ 与起始状态 $\mathbf{x}_0$ 无关；（3）加性高斯噪声 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 不改变 $\mathbf{K}_t$（*确定性等价*）。
:::

::: {.col .fig}
@fig:ch14-rl-riccati-backward
:::
:::
:::

::: {.slide title="双积分器：LQR 导出 PD 控制器" layout="tight"}
[无限时域稳态反馈]{.kicker}

@-optimal-control-riccati-lqr

:::

::: {.slide title="双积分器：LQR 导出 PD 控制器（续）" layout="tight"}
[无限时域稳态反馈]{.kicker}

把 `riccati_lqr` 应用于由加速度 $u_t$ 驱动的 1D 车辆 $\mathbf{x}_t = (p_t, v_t)^\top$，自动导出比例-微分（PD）控制器 $u_t^* = -k_p p_t - k_v v_t$：

@!optimal-control-riccati-lqr

- **渐近稳定：** 当 $H \to \infty$，$\mathbf{P}_t \to \mathbf{P}_\infty$（离散代数 Riccati 方程），使 $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 的全部特征值严格落在单位圆内（$\rho < 1$）。

:::

::: {.slide title="控制努力惩罚 vs. 阻尼速度"}
[双积分器的闭环轨迹]{.kicker}

从初始位置 $\mathbf{x}_0 = (1, 0)^\top$ 出发扫描控制惩罚 $R \in \{0.01, 0.10, 1.00\}$，展示 $\mathbf{R}$ 如何在执行器努力与收敛速度之间权衡：

::: {.cols .vc}
::: {.col}
- **控制便宜（$R = 0.01$）：** 高增益 $\mathbf{K}_\infty = [7.613, 4.585]$ 快速收缩状态误差（$\rho = 0.761$，值 $P_{00} = 6.02$）。
- **控制昂贵（$R = 1.00$）：** 温和增益 $\mathbf{K}_\infty = [0.930, 1.395]$ 缓慢制动（$\rho = 0.930$，值 $P_{00} = 15.00$）。
:::

::: {.col .fig}
@!optimal-control-riccati-plot
:::
:::
:::

::: {.slide title="Pendulum-v1 连续控制基准"}
[非线性控制基准]{.kicker}

::: {.cols .vc}
::: {.col}
$$\dot{\vartheta}_{t+1} = \textrm{clip}\!\left(\dot{\vartheta}_t + \Big(\frac{3g}{2l}\sin\vartheta_t + \frac{3}{ml^2}u_t\Big)\Delta t,\; -8,\; 8\right)$$

- **严重欠驱动：** 电机转矩被裁剪到 $u_t \in [-2, 2]$，而水平位置（$\vartheta = \pi/2$）处的峰值重力为 $\frac{1}{2}mgl = 5 > 2$。
- **阶段代价与平衡线：** $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$；随机乱打得分约 $-1{,}200$，而荡起并保持平均 **约 $-200$ 或更好**（随机起点）。
:::

::: {.col .fig}
@fig:ch14-rl-pendulum-physics
:::
:::
:::

::: {.slide title="在平衡点处线性化非线性物理"}
[一阶泰勒近似]{.kicker}

对不动点 $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$ 附近的光滑非线性系统 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$，一阶泰勒展开给出 $(\delta\mathbf{x}_t, \delta u_t)$ 的局部线性模型：

$$\delta\mathbf{x}_{t+1} \approx \mathbf{A}\,\delta\mathbf{x}_t + \mathbf{B}\,\delta u_t, \qquad \mathbf{A} = \frac{\partial f}{\partial \mathbf{x}}(\mathbf{x}^*, u^*), \quad \mathbf{B} = \frac{\partial f}{\partial u}(\mathbf{x}^*, u^*)$$

- **`Pendulum-v1` 的竖直平衡点：** 在 $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$、$u^* = 0$ 处，$\sin\vartheta_t \approx \vartheta_t$ 给出不稳定顶部鞍点附近精确的局部线性模型 $(\mathbf{A}_p, \mathbf{B}_p)$。
:::

::: {.slide title="用局部 LQR 稳定竖直摆"}
[把不稳定特征值移进单位圆]{.kicker}

计算 `Pendulum-v1` 在竖直平衡点 $\vartheta = 0$ 处的精确 Jacobian $(\mathbf{A}_p, \mathbf{B}_p)$ 并运行 Riccati 递归，即可稳定该鞍点：

@!optimal-control-upright-lqr

- **开环不稳定 vs. 闭环稳定：** 开环 Jacobian 有一个不稳定特征值 $\lambda_1 = 1.2133 > 1$（倾角每步增长 $21\%$）；LQR 增益 $\mathbf{K}_\infty = [19.693, 5.263]$ 把两个特征值都拉进单位圆内（$0.8537$ 与 $0.2467$）。
:::

::: {.slide title="局部 LQR 失效之处：转矩饱和"}
[欠驱动与捕获盆地]{.kicker}

重力以转矩 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ 把摆往下拉，而电机被裁剪到 $|u_t| \leq 2$，在 $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$（$23.6^\circ$）处设定一条静态保持边界：

@!optimal-control-lqr-basin

- **盆地的锐利阈值：** 从 $\vartheta_0 = 0.20$ 或 $0.40\text{ rad}$ 出发，裁剪后的线性 LQR 能接住并以 $\vartheta_{200} = 0.000\text{ rad}$ 平衡杆。
- **盆地之外失效：** 在 $\vartheta_0 = 0.50\text{ rad}$（$5\sin 0.50 = 2.40 > 2$）或从底部（$\vartheta_0 = \pi$）出发，全转矩 $u = -2$ 无法对抗重力；荡起需要多圈**能量注入**。从 $0.60\text{ rad}$ 出发杆同样坠落，且只是在多圈荡动后靠运气被接住。
:::

::: {.slide title="迭代 LQR（iLQR）：轨迹线性化"}
[Gauss–Newton 轨迹优化]{.kicker}

::: {.cols .vc}
::: {.col}
$$v_t^{\textrm{new}} = \bar{v}_t + \alpha\,k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t)$$

- **平滑转矩压缩：** $u_t = 2\tanh(v_t)$ 以可微方式施加 $u_t \in (-2, 2)$。
- **后向 Riccati + 前向线搜索：** 计算时变 Jacobian $(\mathbf{A}_t, \mathbf{B}_t)$，后向求解 $(k_t, \mathbf{K}_t)$，并用回溯 $\alpha$ 展开真实非线性物理。
:::

::: {.col .fig}
@fig:ch14-rl-ilqr-cycle
:::
:::
:::

::: {.slide title="iLQR 发现多阶段能量注入" layout="tight"}
[从底部的非线性荡起]{.kicker}

::: {.cols .vc}
::: {.col}
从悬挂平衡点 $(\pi, 0)$ 出发，iLQR 在 35 次迭代中发现一个跨 $H = 80$ 步（$4.0\text{ s}$）的三阶段荡起与捕获轨迹：

- **第 0–10 步（后摆）：** 向左推（$u_0 = -1.78$）到 $\vartheta_{10} = 2.65\text{ rad}$。
- **第 10–30 步（能量注入）：** 反转转矩（$u_{20} = +1.68$），荡过底部到 $\vartheta_{30} = 4.04\text{ rad}$。
- **第 30–80 步（甩与接）：** 再次反转（$u_{40} = -1.83$），上升途中仍以 $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$ 运动，并在 $\vartheta_{80} = 0.0001\text{ rad}$ 处制动到静止。
:::

::: {.col}
@!optimal-control-ilqr-swingup[out=2]
:::
:::
:::

::: {.slide title="iLQR 发现多阶段能量注入（续）"}
[从底部的非线性荡起]{.kicker}

从悬挂起点到捕获的竖直状态，每 10 步一次的荡起轨迹：

@!optimal-control-ilqr-swingup[out=1]
:::

::: {.slide title="开环 vs. TV-LQR vs. 前移时域 MPC"}
[从轨迹计划到闭环控制]{.kicker}

::: {.cols .vc}
::: {.col}
1. **开环（$u_t = \bar{u}_t$）：** 无视状态 $\mathbf{x}_t$ 施加预定转矩；任何撞击都会使不稳定的顶部鞍点坠落。
2. **TV-LQR（$v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$）：** 以零在线成本为路径围出局部反馈管，但被推出管外即失效。
3. **前移时域 MPC：** 每一步从测量的 $\mathbf{x}_t$ 重新求解 iLQR，以平移计划热启动，施加 $u_{t|t}^*$，并在 $t+1$ 重新规划。若热启动的计划错过顶部，它就规划一次全新的 60 步荡起。
:::

::: {.col .fig .big}
@fig:ch14-rl-control-hierarchy
:::
:::
:::

::: {.slide title="t = 45 处冲量下的扰动抑制" layout="tight"}
[测试开环、TV-LQR 与 MPC]{.kicker}

::: {.cols .vc}
::: {.col .narrow}
在第 $t = 45$ 步施加外部角速度踢 $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$（恰在摆爬向捕获盆地时），把三种控制器区分开来：
:::

::: {.col}
@!optimal-control-mpc-comparison[out=2]
:::
:::
:::

::: {.slide title="t = 45 处冲量下的扰动抑制（续）" layout="tall-output"}
[测试开环、TV-LQR 与 MPC]{.kicker}

每种踢量下各控制器的最终角度与回报：

@!optimal-control-mpc-comparison[out=1]
:::

::: {.slide title="相图与从强撞击中恢复"}
[为何在线重新规划必不可少]{.kicker}

比较下面三幅面板，看局部 LQR、轨迹优化与前移时域重新规划如何相互配合：

![](../img/mdl-rl-optimal-control.svg){.nostretch width=58%}

- **中等撞击（$\Delta\dot{\vartheta} = +0.5$）：** 开环坠落（$\vartheta_{120} = -2.94$），而 TV-LQR 与 MPC 都在线性管内吸收扰动（$\vartheta_{120} = 0.000$）。
- **强撞击（$\Delta\dot{\vartheta} = +2.2$）：** 截停向上爬升；TV-LQR 围绕旧计划饱和其线性反馈并失败（$\vartheta_{120} = +1.96$），而 **MPC 看到热启动的计划错过顶部，重新播种一次全新荡起，并把 $\vartheta_{120}$ 恢复到 $0.000$**。
:::

::: {.slide title="经典最优控制 vs. 强化学习"}
[跨社区的统一词典]{.kicker}

::: {.cols .vc}
::: {.col}
- **变量与目标：** 最优控制最小化 $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$ 上的阶段代价 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$；RL 最大化折扣回报 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$。
- **备份：** $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 上的 Riccati 递归，对应 $V(s), Q(s, a)$ 上的 贝尔曼算子 $\mathcal{T}$。
- **未知物理：** 系统辨识 + MPC 直接桥接到基于模型的 RL（§{sec_model_based}）与无模型策略梯度（§{sec_policygradient}）。
:::

::: {.col .fig .big}
@fig:ch14-rl-control-vs-rl
:::
:::
:::

::: {.slide title="概念自测：LQR、iLQR 与 MPC"}
[检验你的理解]{.kicker}

检验你对 Riccati 备份、转矩饱和与前移时域控制的直觉：

1. **Riccati 的维数：** 对 $d = 36$ 个状态维度的人形机器人，一个每轴 10 区间的粗网格需要多少条目，相比对称 Riccati 矩阵 $\mathbf{P}_t$？
2. **确定性等价：** 若零均值高斯阵风 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 扰动线性双积分器 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$，最优反馈增益 $\mathbf{K}_t$ 如何变化？
3. **TV-LQR vs. MPC：** TV-LQR 为何能在 $t = 45$ 的 $+0.5\text{ rad/s}$ 冲量下恢复，却在 $+2.2\text{ rad/s}$ 冲量下彻底失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 每轴 10 区间的网格需要 $10^{36}$ 个单元，而 $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ 只有 $d(d+1)/2 = 36 \times 37 / 2 = 666$ 个独立数。
2. $\mathbf{K}_t$ 完全不变。在 $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$ 中，$\mathbf{w}$ 的线性交叉项消失，而 $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ 只加上一个与 $\mathbf{u}$ 无关的常数。
3. $+0.5\text{ rad/s}$ 的推使杆仍留在名义轨迹周围的局部线性管内，而 $+2.2\text{ rad/s}$ 把它敲回下方，那里转矩饱和，需要一次全新的多圈能量注入（由 MPC 重新规划）。
:::
:::

::: {.slide title="小结：经典最优控制方法"}
[要点]{.kicker}

| 方法 | 动力学与代价模型 | 策略形式与能力 |
|:--|:--|:--|
| **有限/无限时域 LQR** | 线性 $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$，二次 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | 经后向 Riccati 递归得到精确线性反馈 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ |
| **局部平衡点 LQR** | 不动点 $(\mathbf{x}^*, u^*)$ 处的 Jacobian 线性化 $(\mathbf{A}, \mathbf{B})$ | 在执行器饱和限度内局部稳定不稳定平衡点 |
| **迭代 LQR（iLQR）** | 沿名义展开的时变 Jacobian $(\mathbf{A}_t, \mathbf{B}_t)$ | 经后向 Riccati + 线搜索发现非线性多圈轨迹 |
| **TV-LQR 跟踪** | 名义 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 周围的线性扰动管 | 对小扰动的闭环反馈 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ |
| **前移时域 MPC** | 在线从 $\mathbf{x}_t$ 重新求解有限时域优化 | 全局闭环恢复；大撞击后规划全新荡起 |
:::

