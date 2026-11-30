```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 反向传播
:label:`sec_backprop`

在 :numref:`sec_mlp-implementation` 中，我们训练了 Fashion-MNIST MLP 的全部 $203{,}530$ 个参数，却没手写一个导数：自动微分替我们算出了每个梯度。:numref:`sec_autograd` 给出了通用原理——反向模式自动微分把前向传播记录为计算图，再从标量损失出发沿链式法则反向遍历。

本节为多层感知机打开这个黑箱。一整个 MLP 只需要**三条局部矩阵微积分规则**：矩阵乘法、带广播的偏置加法、逐元素激活。走完它们即可回答三个关键的工程问题：

1. 一次反向传播如何以约 $2\times$ 前向传播的算术代价，算出数十万个偏导数？
2. 为什么训练比推理消耗多得多的 GPU 内存？为什么这块内存随小批量大小 $n$ 与深度 $K$ 线性增长？
3. 死 ReLU 单元与消失/爆炸的梯度是如何从反向递推中机械地产生的？

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 计算图

### 一个小图

以最赤裸的形式复习反向模式微分，考虑三标量表达式 $e = (a + b)\,c$ 在 $a = 2, b = 1, c = -3$ 处的取值（:numref:`fig_mdl-mlp-backprop-small`）。*前向传播*（自左向右）计算 $u = a + b = 3$ 与 $e = u\,c = -9$。*反向传播*（自右向左）播下 $\partial e / \partial e = 1$，并在每个节点施加一个局部导数：

- 在乘法节点 $e = u\,c$：$\partial e / \partial u = c = -3$，$\partial e / \partial c = u = 3$。
- 在加法节点 $u = a + b$：$\partial u / \partial a = \partial u / \partial b = 1$，故 $\partial e / \partial a = \partial e / \partial b = -3$。

![$e = (a + b)\,c$ 在 $a = 2, b = 1, c = -3$ 处的计算图：黑色为前向值，红色为反向模式导数 $\partial e / \partial (\cdot)$。](../img/mdl-mlp-backprop-small.svg)
:label:`fig_mdl-mlp-backprop-small`

注意这里已经显形的两条普适规则：(i) 加法节点把进来的梯度原封不动地复制给每个加数，而乘法节点把进来的梯度乘以*另一个*因子（因此前向传播必须缓存 $u$ 与 $c$）；(ii) 反向传播按*逆拓扑序*遍历计算图。

### MLP 的计算图

现在考虑我们的单隐藏层 MLP（:numref:`fig_forward`）：小批量 $\mathbf{X} \in \mathbb{R}^{n \times d}$，参数 $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$、$\mathbf{b}^{(1)} \in \mathbb{R}^h$、$\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$、$\mathbf{b}^{(2)} \in \mathbb{R}^q$，$\ell_2$ 权重衰减惩罚 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$：

$$
\begin{aligned}
\mathbf{Z} &= \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}, \\
\mathbf{H} &= \phi(\mathbf{Z}), \\
\mathbf{O} &= \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}, \\
J &= L(\mathbf{O}, \mathbf{Y}) + s,
\end{aligned}
$$
:eqlabel:`eq_backprop-forward`

其中 $L$ 是小批量上的平均交叉熵损失，$\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ 是 Frobenius 范数的平方。

![带权重衰减的单隐藏层 MLP（$d = 784, h = 256, q = 10$）前向传播的计算图。参数节点着色；每个权重矩阵同时喂给它所属的仿射层与正则化惩罚 $s$。](../img/mdl-mlp-forward-graph.svg)
:label:`fig_forward`

## 穿过 MLP 的反向传播

### 矩阵的局部规则

对任意矩阵 $\mathbf{A}$，记 $\partial J / \partial \mathbf{A}$ 为与 $\mathbf{A}$ *完全同形*的偏导数矩阵 $(\partial J / \partial a_{ij})$。三条局部向量—雅可比规则（:numref:`subsec_mdl-layer-vjp`）即可处理 MLP 的每一层：

1. **矩阵乘法（$\mathbf{A} = \mathbf{X}\mathbf{W}$，$\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$）：** 给定上游梯度 $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$，由 $a_{ij} = \sum_r x_{ir} w_{rj}$，链式法则给出 $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ 与 $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$，写成矩阵形式：
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   注意形状如何严丝合缝：$\mathbf{X}^\top\mathbf{G}$ 是 $(d \times n)(n \times h) = d \times h$（与 $\mathbf{W}$ 同形），$\mathbf{G}\mathbf{W}^\top$ 是 $(n \times h)(h \times d) = n \times d$（与 $\mathbf{X}$ 同形）。与标量乘法一样，计算 $\partial J / \partial \mathbf{W}$ 需要缓存输入 $\mathbf{X}$，而计算 $\partial J / \partial \mathbf{X}$ 则把误差信号经 $\mathbf{W}^\top$ 向后传。
2. **带广播的偏置加法（$\mathbf{Z} = \mathbf{A} + \mathbf{b}$，$\mathbf{b} \in \mathbb{R}^h$）：** 由于 $b_j$ 被加到第 $j$ 列的每一行 $i$ 上，$\partial J / \partial \mathbf{A} = \mathbf{G}$ 原样直通，而 $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ 把 $\mathbf{G}$ 沿 $n$ 个样本（行）求和。
3. **逐元素激活（$\mathbf{H} = \phi(\mathbf{Z})$）：** 由于 $h_{ij} = \phi(z_{ij)}$ 只依赖条目 $(i, j)$，上游梯度被局部激活斜率逐条目门控（Hadamard 积 $\odot$）：
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

### 反向传播

从 $\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$（:numref:`subsec_softmax_and_derivatives`，其中 $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$、$\mathbf{Y} \in \{0, 1\}^{n \times q}$ 为独热标签矩阵）与 $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$ 出发，把三条规则按逆拓扑序从输出到输入施加，即得完整的 MLP 反向传播：

$$
\begin{aligned}
\frac{\partial J}{\partial \mathbf{O}} &= \frac{1}{n}\bigl(\hat{\mathbf{Y}} - \mathbf{Y}\bigr), \\
\frac{\partial J}{\partial \mathbf{W}^{(2)}} &= \mathbf{H}^\top \frac{\partial J}{\partial \mathbf{O}} + \lambda \mathbf{W}^{(2)}, \qquad
\frac{\partial J}{\partial \mathbf{b}^{(2)}} = \Bigl(\frac{\partial J}{\partial \mathbf{O}}\Bigr)^\top \mathbf{1}, \\
\frac{\partial J}{\partial \mathbf{H}} &= \frac{\partial J}{\partial \mathbf{O}}\, \mathbf{W}^{(2)\top}, \\
\frac{\partial J}{\partial \mathbf{Z}} &= \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}), \\
\frac{\partial J}{\partial \mathbf{W}^{(1)}} &= \mathbf{X}^\top \frac{\partial J}{\partial \mathbf{Z}} + \lambda \mathbf{W}^{(1)}, \qquad
\frac{\partial J}{\partial \mathbf{b}^{(1)}} = \Bigl(\frac{\partial J}{\partial \mathbf{Z}}\Bigr)^\top \mathbf{1}.
\end{aligned}
$$
:eqlabel:`eq_backprop-mlp`

对一般的 $K$ 层 MLP（$\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$），每一层 $k = K-1, \ldots, 1$ 执行完全相同的两步模块：

$$
\begin{aligned}
\frac{\partial J}{\partial \mathbf{Z}^{(k)}} &= \Bigl(\frac{\partial J}{\partial \mathbf{Z}^{(k+1)}}\, \mathbf{W}^{(k+1)\top}\Bigr) \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr), \\
\frac{\partial J}{\partial \mathbf{W}^{(k)}} &= \mathbf{H}^{(k-1)\top} \frac{\partial J}{\partial \mathbf{Z}^{(k)}} + \lambda \mathbf{W}^{(k)}.
\end{aligned}
$$

### 一个手算例子

在一个微型网络（$n = 1, d = h = 2, q = 1$，ReLU 激活，零偏置，$\lambda = 0$，平方损失 $L = \frac{1}{2}(o - y)^2$）上手算一遍 :eqref:`eq_backprop-mlp`：

$$
\mathbf{X} = \begin{bmatrix} 1 & 2 \end{bmatrix},\quad
\mathbf{W}^{(1)} = \begin{bmatrix} \phantom{-}1 & 0 \\ -1 & 1 \end{bmatrix},\quad
\mathbf{W}^{(2)} = \begin{bmatrix} \phantom{-}2 \\ -1 \end{bmatrix},\quad
y = 0.
$$
:eqlabel:`eq_backprop-example`

前向传播（:numref:`fig_mdl-mlp-backprop-graph`）中，$\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$，$\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$（单元 1 不活跃），$o = \mathbf{H}\mathbf{W}^{(2)} = -2$，$L = \frac{1}{2}(-2)^2 = 2$。反向传播中，$\partial L / \partial o = o - y = -2$，且

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{W}^{(2)}} &= \mathbf{H}^\top \frac{\partial L}{\partial o} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}(-2) = \begin{bmatrix} \phantom{-}0 \\ -4 \end{bmatrix}, \\
\frac{\partial L}{\partial \mathbf{H}} &= \frac{\partial L}{\partial o}\,\mathbf{W}^{(2)\top} = \begin{bmatrix} -4 & 2 \end{bmatrix}, \\
\frac{\partial L}{\partial \mathbf{Z}} &= \begin{bmatrix} -4 & 2 \end{bmatrix} \odot \begin{bmatrix} 0 & 1 \end{bmatrix} = \begin{bmatrix} 0 & 2 \end{bmatrix}, \\
\frac{\partial L}{\partial \mathbf{W}^{(1)}} &= \mathbf{X}^\top \frac{\partial L}{\partial \mathbf{Z}} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}\begin{bmatrix} 0 & 2 \end{bmatrix} = \begin{bmatrix} 0 & 2 \\ 0 & 4 \end{bmatrix}.
\end{aligned}
$$

注意 $\partial L / \partial \mathbf{W}^{(1)}$ 的整个第一列都是零：因为 $z_1 = -1 < 0$，$\phi'(z_1) = 0$ 挡住了上游梯度 $\partial L / \partial h_1 = -4$，使之无法到达任何喂给单元 1 的权重。

![手算例子 :eqref:`eq_backprop-example` 的前向值（黑）与反向梯度（红）。由于 $z_1 = -1 < 0$，ReLU 门把 $\partial L / \partial z_1$ 与 $\partial L / \partial \mathbf{W}^{(1)}$ 的第一列清零。](../img/mdl-mlp-backprop-graph.svg)
:label:`fig_mdl-mlp-backprop-graph`

### 在小批量上核对反向传播

把 :eqref:`eq_backprop-mlp` 实现为 `mlp_backward`，在 64 位浮点下、对一个随机的 $256 \times 784$ 小批量（$h = 256, q = 10, \lambda = 10^{-3}$）与各框架的自动微分核对：

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab mxnet
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = npx.relu(Z)
    Y_hat = npx.softmax(H @ W2 + b2, axis=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2, db2 = H.T @ G_O + lambd * W2, G_O.sum(axis=0)
    G_Z = (G_O @ W2.T) * (Z > 0)  # dJ/dH, then dJ/dZ
    dW1, db1 = X.T @ G_Z + lambd * W1, G_Z.sum(axis=0)
    return dW1, db1, dW2, db2
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab pytorch
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = torch.relu(Z)
    Y_hat = torch.softmax(H @ W2 + b2, dim=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2, db2 = H.T @ G_O + lambd * W2, G_O.sum(dim=0)
    G_Z = (G_O @ W2.T) * (Z > 0)  # dJ/dH, then dJ/dZ
    dW1, db1 = X.T @ G_Z + lambd * W1, G_Z.sum(dim=0)
    return dW1, db1, dW2, db2
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab tensorflow
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = tf.nn.relu(Z)
    Y_hat = tf.nn.softmax(H @ W2 + b2, axis=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2 = tf.matmul(H, G_O, transpose_a=True) + lambd * W2
    G_Z = tf.matmul(G_O, W2, transpose_b=True) * tf.cast(Z > 0, Z.dtype)
    dW1 = tf.matmul(X, G_Z, transpose_a=True) + lambd * W1
    return dW1, tf.reduce_sum(G_Z, 0), dW2, tf.reduce_sum(G_O, 0)
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab jax
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = jax.nn.relu(Z)
    Y_hat = jax.nn.softmax(H @ W2 + b2, axis=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2, db2 = H.T @ G_O + lambd * W2, G_O.sum(axis=0)
    G_Z = (G_O @ W2.T) * (Z > 0)  # dJ/dH, then dJ/dZ
    dW1, db1 = X.T @ G_Z + lambd * W1, G_Z.sum(axis=0)
    return dW1, db1, dW2, db2
```

生成一个随机 256 样本的小批量，维度与初始化与 :numref:`sec_mlp-implementation` 完全一致、外加 $\lambda = 10^{-3}$，把 `mlp_backward` 与各框架内置的自动微分比较。遵循梯度检查的最佳实践：在 64 位浮点下运行（其约 $10^{-16}$ 的舍入地板能干净地暴露哪怕微小的代数错误），并报告每个参数张量的最大相对差异。

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab mxnet
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = 'float64'  # 64-bit floating point throughout the check
X = mnp.random.normal(size=(n, d), dtype=f64)
y = mnp.random.randint(0, q, (n,))
params = [mnp.random.normal(0, 0.01, (d, h), dtype=f64), mnp.zeros(h, f64),
          mnp.random.normal(0, 0.01, (h, q), dtype=f64), mnp.zeros(q, f64)]
for p in params:
    p.attach_grad()
W1, b1, W2, b2 = params
with autograd.record():
    O = npx.relu(X @ W1 + b1) @ W2 + b2
    J = (-npx.pick(npx.log_softmax(O), y).mean()
         + lambd / 2 * ((W1 ** 2).sum() + (W2 ** 2).sum()))
J.backward()  # automatic differentiation
grads = mlp_backward(X, npx.one_hot(y, q, dtype=f64), *params, lambd)
for name, p, g in zip(['W1', 'b1', 'W2', 'b2'], params, grads):
    rel = mnp.abs(p.grad - g).max() / mnp.abs(p.grad).max()
    print(f'{name}: relative difference {float(rel):.1e}')
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab pytorch
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = torch.float64  # 64-bit floating point throughout the check
X, y = torch.randn(n, d, dtype=f64), torch.randint(0, q, (n,))
params = [torch.randn(d, h, dtype=f64) * 0.01, torch.zeros(h, dtype=f64),
          torch.randn(h, q, dtype=f64) * 0.01, torch.zeros(q, dtype=f64)]
for p in params:
    p.requires_grad_(True)
W1, b1, W2, b2 = params
J = (F.cross_entropy(torch.relu(X @ W1 + b1) @ W2 + b2, y)
     + lambd / 2 * ((W1 ** 2).sum() + (W2 ** 2).sum()))
J.backward()  # automatic differentiation
with torch.no_grad():
    grads = mlp_backward(X, F.one_hot(y, q).to(f64), *params, lambd)
for name, p, g in zip(['W1', 'b1', 'W2', 'b2'], params, grads):
    rel = (p.grad - g).abs().max() / p.grad.abs().max()
    print(f'{name}: relative difference {float(rel):.1e}')
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab tensorflow
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = tf.float64  # 64-bit floating point throughout the check
X = tf.random.normal((n, d), dtype=f64)
y = tf.random.uniform((n,), 0, q, dtype=tf.int32)
params = [tf.Variable(tf.random.normal((d, h), stddev=0.01, dtype=f64)),
          tf.Variable(tf.zeros(h, f64)),
          tf.Variable(tf.random.normal((h, q), stddev=0.01, dtype=f64)),
          tf.Variable(tf.zeros(q, f64))]
W1, b1, W2, b2 = params
with tf.GradientTape() as tape:
    O = tf.nn.relu(X @ W1 + b1) @ W2 + b2
    J = (tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(y, O))
         + lambd / 2 * (tf.reduce_sum(W1 ** 2) + tf.reduce_sum(W2 ** 2)))
auto = tape.gradient(J, params)  # automatic differentiation
grads = mlp_backward(X, tf.one_hot(y, q, dtype=f64), *params, lambd)
for name, a, g in zip(['W1', 'b1', 'W2', 'b2'], auto, grads):
    rel = tf.reduce_max(tf.abs(a - g)) / tf.reduce_max(tf.abs(a))
    print(f'{name}: relative difference {float(rel):.1e}')
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab jax
jax.config.update('jax_enable_x64', True)  # 64-bit is off by default
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = jnp.float64  # 64-bit floating point throughout the check
keys = jax.random.split(d2l.get_key(), 4)
X = jax.random.normal(keys[0], (n, d), f64)
y = jax.random.randint(keys[1], (n,), 0, q)
params = [jax.random.normal(keys[2], (d, h), f64) * 0.01, jnp.zeros(h, f64),
          jax.random.normal(keys[3], (h, q), f64) * 0.01, jnp.zeros(q, f64)]

def objective(params):
    W1, b1, W2, b2 = params
    O = jax.nn.relu(X @ W1 + b1) @ W2 + b2
    return (optax.softmax_cross_entropy_with_integer_labels(O, y).mean()
            + lambd / 2 * ((W1 ** 2).sum() + (W2 ** 2).sum()))

auto = jax.grad(objective)(params)  # automatic differentiation
grads = mlp_backward(X, jax.nn.one_hot(y, q, dtype=f64), *params, lambd)
for name, a, g in zip(['W1', 'b1', 'W2', 'b2'], auto, grads):
    rel = jnp.abs(a - g).max() / jnp.abs(a).max()
    print(f'{name}: relative difference {float(rel):.1e}')
```


每个参数梯度都与自动微分匹配到 $10^{-15}$ 的相对误差之内，即双精度机器精度 $2.2 \times 10^{-16}$ 的几个单位。

## 内存与计算

### 存储的激活 vs. 参数内存

看 :eqref:`eq_backprop-mlp`：要在反向传播中计算 $\partial J / \partial \mathbf{W}^{(2)}$ 与 $\partial J / \partial \mathbf{W}^{(1)}$，前向传播必须保留 $\mathbf{X}$、$\mathbf{H}$（对 ReLU 而言它还编码了掩码 $\mathbf{Z} > 0$）与 $\hat{\mathbf{Y}}$。在我们的 Fashion-MNIST MLP（$d = 784, h = 256, q = 10$、小批量 $n = 256$）上，这些缓存张量持有

$$256 \times 784 + 256 \times 256 + 256 \times 10 = 268{,}800\textrm{ floats} \approx 1.1\textrm{ MB},$$

已经超过 $203{,}530$ 个参数（约 $0.8\textrm{ MB}$）。在 $K$ 层网络中，激活内存随批量大小 $n$ 与深度 $K$ *都*线性增长；而推理可以在算完下一层后立即丢弃每一层的激活。

### 算术代价

前向传播中，每个样本执行 $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ 次乘加。反向传播中，每个内部的矩阵乘 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 会派生*两个*同尺寸的反向矩阵乘（权重用 $\mathbf{H}^{(k-1)\top}\mathbf{G}$、下层激活用 $\mathbf{G}\mathbf{W}^{(k)\top}$），而第一层只需要 $\mathbf{X}^\top\mathbf{G}_Z$（因为不需要 $\partial J / \partial \mathbf{X}$）。对我们的两层 MLP，反向传播因此要 $d h + 2 h q = 205{,}824$ 次乘加，与前向大致相同：第一层承担了几乎全部工作量，而它只需一次反向乘积。在深网络中几乎每层都是内部层，反向传播约花前向 $2\times$ 的代价，一个完整的训练步约 $3\times$ 前向推理。无论哪种方式，全部 $203{,}530$ 个导数只多花一两次前向传播；而单侧有限差分为*一个*标量参数就要多花一次前向传播。

## 小结

穿过多层感知机的反向传播可归结为按逆拓扑序施加的三条局部矩阵规则：对矩阵乘积 $\mathbf{A} = \mathbf{X}\mathbf{W}$ 用 $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ 与 $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$，对广播偏置用行求和 $\mathbf{G}^\top\mathbf{1}$，对激活用逐元素门控 $\mathbf{G} \odot \phi'(\mathbf{Z})$；凡参数同时喂给数据损失与权重衰减之处，进入的梯度求和。由于 $\mathbf{X}^\top\mathbf{G}$ 依赖每层的前向输入，训练必须在前向扫描中缓存中间激活，需要 $O(nKh)$ 的内存、随批量与深度线性增长。作为回报，一次反向扫描至多以约两倍前向传播的 FLOPs 算出全部参数梯度。

## 练习

1. **一个层的雅可比。** 标量 $J$ 对 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 的梯度具有 $\mathbf{W}^{(2)}$ 的形状。矩阵 $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ 对 $\mathbf{W}^{(2)}$ 的导数则是个更大的对象：四个下标的每种组合都有一个条目 $\partial o_{ij} / \partial w_{rt}$。
    1. $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 有多少个条目？其中最多能有多少个非零？
    1. 求值链式法则 $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$，恢复 $\mathbf{H}^\top \partial J / \partial \mathbf{O}$。
    1. 对 :numref:`sec_mlp-implementation` 中 $n = 256$ 的 MLP，$\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 在 32 位浮点下要占多少内存？解释为什么反向传播从不构造它。

1. **更深网络的内存。** 考虑一个 $d$ 输入、$q$ 输出、$K$ 层的 MLP，其中 $K - 1$ 个隐藏层都是宽度 $h$ 的 ReLU 层，在 $n$ 个样本的小批量上训练。
    1. 用正文 $K$ 层的步骤，列出反向传播要读取的值并计数。再数参数。
    1. 预测可以在下一个层用完每个值后立即丢弃它。数出预测任一时刻持有的最大值数。
    1. 对 $d = 784$、$h = 256$、$q = 10$，找出存储的值数超过参数数的最小小批量大小，分别对 $K = 2$ 与 $K = 11$。
1. [code] **梯度检查。** 在自动微分出现之前，手写的反向传播要靠有限差分核对。
    1. 取 $\mathbf{W}^{(1)}$ 的一个条目 $w$，把 `mlp_backward` 给出的梯度与中心差分 $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ 比较，$\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$，各在 32 位与 64 位浮点下做一次。把相对误差对 $\epsilon$ 画在对数轴上。
    1. 解释曲线的形状。哪种误差随 $\epsilon$ 减小、哪种随 $\epsilon$ 增大，两种精度下各在哪里达到平衡？
    1. 当某个预激活落在 $0$ 的 $\epsilon$ 邻域内时，检查可能在梯度正确的情况下失败。解释原因，以及如何避免。
1. **前向模式。** 反向传播在输出端播下 $\partial J / \partial J = 1$ 并反向扫描计算图。前向模式微分则在一个选定的标量参数 $w$ 处播下 $\partial w / \partial w = 1$ 并前向扫描：每个节点由其输入的导数计算自己的值对 $w$ 的导数。
    1. 用前向模式重算 :eqref:`eq_backprop-example` 中网络的 $\partial L / \partial \mathbf{W}^{(1)}$，$\mathbf{W}^{(1)}$ 的每个条目一次扫描。
    1. 每种模式各需要多少次扫描才能拿到该网络的全部六个权重梯度？前向模式在每次扫描中都重复计算、而反向模式只算一次的是哪些乘积？

    *改编自 Simon Prince，
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 7.12 与 7.13。*

1. [extended] **自动微分引擎。** ● 构建一个微型的自动微分引擎，并用它重算 :eqref:`eq_backprop-example` 中网络的梯度。
    1. 写一个标量 `Value` 类：为每个结果记录其输入与产生它的运算（即计算图），支持 `+`、`*` 与 `relu`。（*提示：* 实现 `__add__` 与 `__mul__`，让每次都返回一个新的 `Value`，持有对父节点的引用和一个把梯度传一步的小函数。）
    1. 实现 `backward()`：把图拓扑排序，给输出的梯度播下 $1$，按逆序访问节点，让每个节点把梯度传给父节点。当一个值被使用多次时，确保梯度是*累加*的（`+=`，而非 `=`）。
    1. 用你的引擎重算 :numref:`fig_mdl-mlp-backprop-small` 的图与手算例子 :eqref:`eq_backprop-example`（把矩阵乘展开成标量），并把梯度与本节推导的比较。
    1. 考虑这样一条链：标量输入 $x$ 产生 $v_i = f_i(x)$（$i = 1, 2, 3$），中间值 $m = v_1 + v_2 + v_3$，值 $p_j = g_j(m)$（$j = 1, 2, 3$），损失 $L = p_1 + p_2 + p_3$。记 $\alpha_i = f_i'(x)$、$\beta_j = g_j'(m)$。按路径求和的链式法则要枚举 $3 \times 3 = 9$ 条从 $x$ 到 $L$ 的路径，每条贡献乘积 $\alpha_i \beta_j$。证明你的引擎改为在 $m$ 处累加一次梯度、算出 $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$，并解释这种共享为什么让反向传播在深网络中负担得起。

    *改编自 Andrej Karpathy，
    [micrograd](https://github.com/karpathy/micrograd)，
    `micrograd/engine.py`。*
   :exlabel:`ex_backprop-autograd-engine`

[Discussions](https://d2l.discourse.group/t/102)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.3]{.kicker}

MLP 中的反向传播与计算图<br>**反向模式 DAG · 局部矩阵规则 · 5 行 MLP 反向传播 · 激活内存与 FLOP 代价**
:::
:::

::: {.slide title="为什么一次反向传播能算出全部 203,530 个梯度"}
[打开黑箱]{.kicker}

::: {.cols .vc}
::: {.col}
- **有限差分 vs. 反向模式：** 对每个标量权重扰动 $w \pm \epsilon$，每步需要 $203{,}530$ 次前向传播；反向模式微分以**至多约 $2\times$ 一次前向传播的 FLOPs** 算出*全部*参数梯度。
- **共享的中间层误差：** 反向传播自顶向下对每层的上游敏感度 $\partial J / \partial \mathbf{Z}^{(k)}$ 只算*一次*，再用一次矩阵乘读出 $\partial J / \partial \mathbf{W}^{(k)}$。
- **训练的内存代价：** 计算 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ 要求把每个隐藏层的前向激活缓存在 $O(nKh)$ 的 GPU 内存中。
:::

::: {.col .fig .big}
@fig:ch04-mlp-backprop-efficiency
:::
:::
:::

::: {.slide title="三节点计算图：前向与反向"}
[计算图 · 标量解剖]{.kicker}

以最赤裸的形式看反向模式微分，跟踪 $e = (a + b)\,c$ 在 $a = 2, b = 1, c = -3$ 处：

::: {.cols .vc}
::: {.col}
- **前向传播（左→右）：** 求值并缓存中间值：先 $u = a + b = 3$，再 $e = u\,c = -9$。
- **反向传播（右→左）：** 播下 $\partial e / \partial e = 1$，按逆拓扑序对每个节点施加一个局部导数：
  - **乘法节点（$e = u\,c$）：** 与*另一个*缓存输入交换并缩放：$\partial e / \partial u = c = -3$、$\partial e / \partial c = u = 3$。
  - **加法节点（$u = a + b$）：** 把进来的梯度原封不动地分给两个分支：$\partial e / \partial a = \partial e / \partial b = -3$。
:::

::: {.col .fig}
![](../img/mdl-mlp-backprop-small.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="带正则化的 MLP 计算图"}
[计算图 · 矩阵 DAG]{.kicker}

对小批量 $\mathbf{X} \in \mathbb{R}^{n \times d}$，我们带 $\ell_2$ 权重衰减 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ 的单隐藏层 MLP 构成一个有向无环图：

::: {.cols .vc}
::: {.col}
- **前向链：** $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$：
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$
- **分支的参数节点（着色）：** 每个权重矩阵 $\mathbf{W}^{(k)}$ 喂*两个*子节点——它的仿射层与 Frobenius 惩罚 $s$。
- **分支处的多元链式法则：** 凡节点喂多条下游路径，其反向梯度是沿全部出边返回的梯度的**和**（`+=`）。
:::

::: {.col .fig}
![](../img/mdl-mlp-forward-graph.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="局部规则 1：矩阵乘法 A = XW"}
[局部矩阵微积分]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}\frac{\partial J}{\partial \mathbf{W}} &= \mathbf{X}^\top\mathbf{G} \in \mathbb{R}^{d \times h}, \\ \frac{\partial J}{\partial \mathbf{X}} &= \mathbf{G}\mathbf{W}^\top \in \mathbb{R}^{n \times d}\end{aligned}$$

- **坐标展开：** 条目 $w_{rj}$ 影响 $j$ 列中的每个样本 $i$（$\sum_i x_{ir} g_{ij}$）；条目 $x_{ir}$ 影响第 $i$ 行的每个输出单元 $j$（$\sum_j g_{ij} w_{rj}$）。
- **形状锁定检查：** $\mathbf{X}^\top\mathbf{G}$ 是把 $(n \times d)$ 与 $(n \times h)$ 乘成 $(d \times h)$ 的*唯一*方式——需要缓存的前向输入 $\mathbf{X}$。
:::

::: {.col .fig}
@fig:ch04-mlp-local-matmul-rule
:::
:::
:::

::: {.slide title="局部规则 2 与 3：广播偏置与激活"}
[局部矩阵微积分]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}\frac{\partial J}{\partial \mathbf{b}} &= \mathbf{G}^\top\mathbf{1}_n, \\ \frac{\partial J}{\partial \mathbf{Z}} &= \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z})\end{aligned}$$

- **广播偏置（$\mathbf{Z} = \mathbf{A} + \mathbf{b}$）：** 把 $\mathbf{G}$ 原样传给 $\mathbf{A}$，并沿批量轴求和（`G.sum(axis=0)`）。
- **逐元素激活（$\mathbf{H} = \phi(\mathbf{Z})$）：** 用局部斜率 $\phi'(z_{ij})$ 逐条目（Hadamard 积 $\odot$）门控上游梯度。
:::

::: {.col .fig}
@fig:ch04-mlp-local-bias-act-rules
:::
:::
:::

::: {.slide title="MLP 的完整五行反向传播"}
[组装反向扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- **自顶向下的功劳分配：** 在 softmax logits 处播下 $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$，读出 $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$。
- **隐藏误差路由：** 把 $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ 投回隐藏单元，经 $\odot\,\phi'(\mathbf{Z})$ 门控，再形成 $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$。
:::

::: {.col .fig .big}
@fig:ch04-mlp-five-line-sweep
:::
:::
:::

::: {.slide title="推广到 K 层：反向递推"}
[深层 MLP 递推]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial J}{\partial \mathbf{Z}^{(k)}} = \Bigl(\frac{\partial J}{\partial \mathbf{Z}^{(k+1)}}\, \mathbf{W}^{(k+1)\top}\Bigr) \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr)$$

- **两步的层模块：** 每个隐藏层 $k = K - 1, \ldots, 1$ 经 $\mathbf{W}^{(k+1)\top}$ 投影上游误差，经 $\odot\,\phi'(\mathbf{Z}^{(k)})$ 门控，再读出 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$。
- **跨深度的乘积链：** 反复乘以 $\mathbf{W}^{(k)\top}$ 与 $\phi'(\mathbf{Z}^{(k)})$，正是深网络中梯度消失或爆炸的缘由。
:::

::: {.col .fig}
@fig:ch04-mlp-k-layer-recurrence
:::
:::
:::

::: {.slide title="手算数值例：前向与反向"}
[手算例子 · 数字]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置（$2 \to 2 \to 1$ ReLU）：** $\mathbf{X} = [1, 2]$，$\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$，$\mathbf{W}^{(2)} = [2, -1]^\top$，$y = 0$，$L = \frac{1}{2}(o - y)^2$。
- **前向：** $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$。
- **反向：** $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$，把 $\nabla\mathbf{W}^{(1)}$ 的第 1 列清零。
:::

::: {.col .fig .big}
@fig:ch04-mlp-worked-numbers
:::
:::
:::

::: {.slide title="在反向图中可视化死 ReLU 门"}
[手算例子 · 图]{.kicker}

检视计算图上的前向值（黑）与反向导数（红），机械地解释**死 ReLU 单元**如何冻结学习：

::: {.cols .vc}
::: {.col}
- **清零的入边列：** 即便单元 1 有很大的上游敏感度 $\partial L / \partial h_1 = -4$，其负预激活 $z_1 = -1 < 0$ 把 ReLU 斜率置为 $\phi'(z_1) = 0$。
- **跨数据集不活跃则永久停滞：** 门控 $\partial L / \partial z_1 = 0$ 把 $\partial L / \partial \mathbf{W}^{(1)}$ 的整个第一列（$\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$）清零，$\mathbf{W}^{(1)}$ 的第 1 列从此不再更新。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-backprop-graph.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用代码实现五行反向传播"}
[反向传播对自动微分的核对]{.kicker}

把五个矩阵方程直接翻译为 `mlp_backward(X, Y, W1, b1, W2, b2, lambd)`：

@-backprop-checking-the-backward-pass-on-a-minibatch-1

::: {.d2l-note}
注意对 ReLU 而言，存下 $\mathbf{H}$（或 $\mathbf{Z}$）就足以在 `G_Z = (G_O @ W2.T) * (Z > 0)` 这行里求值二值掩码 `(Z > 0)`。
:::
:::

::: {.slide title="Float64 梯度检查：与自动微分吻合到 10⁻¹⁵"}
[反向传播对自动微分的核对]{.kicker}

在随机 $256 \times 784$ 小批量上以 64 位浮点（`float64`，机器精度约 $2.2 \times 10^{-16}$）同时运行 `mlp_backward` 与框架的 `autograd`，把推导核对到 $10^{-15}$ 的相对误差之内：

@!backprop-checking-the-backward-pass-on-a-minibatch-2
:::

::: {.slide title="为什么训练比推理耗更多内存"}
[系统代价 · 激活内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **推理（$O(nh)$ 内存）：** 下一层一算完便覆写各层的激活缓冲。
- **训练（$O(nKh)$ 内存）：** 必须缓存 $\mathbf{X}$（$0.80\textrm{ MB}$）、$\mathbf{H}$（$0.26\textrm{ MB}$）与 $\hat{\mathbf{Y}}$（$0.01\textrm{ MB}$），直到反向传播形成 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$。
- **批量缩放：** 即便是单隐藏层 MLP 在 $n = 256$ 处，缓存激活（$1.08\textrm{ MB}$）也超过模型参数（$0.81\textrm{ MB}$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-activation-memory
:::
:::
:::

::: {.slide title="算术代价：深网络中反向为何约 2× 前向"}
[系统代价 · FLOPs]{.kicker}

::: {.cols .vc}
::: {.col}
- **前向传播（每图像 $203{,}264$ 次乘加）：** 每层一次矩阵乘（$\mathbf{X}\mathbf{W}^{(1)}$ 与 $\mathbf{H}\mathbf{W}^{(2)}$）。
- **反向传播（每图像 $205{,}824$ 次乘加）：** 每个内部前向矩阵乘 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 派生**两个**同 FLOP 数的反向矩阵乘（$\mathbf{H}^{(k-1)\top}\mathbf{G}$ 与 $\mathbf{G}\mathbf{W}^{(k)\top}$）。
- **$3\times$ 经验法则：** 在我们的两层 MLP 中反向 ≈ 前向（第一层跳过 $\partial J/\partial \mathbf{X}$）；深堆叠中几乎每层都是内部层，故反向约花 $2\times$ 前向 FLOPs，完整训练步约 $3\times$ 推理 FLOPs。
:::

::: {.col .fig .big}
@fig:ch04-mlp-flop-ratio
:::
:::
:::

::: {.slide title="反向模式 vs. 前向模式与有限差分"}
[系统代价 · 算法比较]{.kicker}

对标量损失 $J: \mathbb{R}^P \to \mathbb{R}$（$P = 203{,}530$），深度学习为何依赖反向模式反向传播，而非前向模式微分或数值有限差分？

| 微分方法 | 一次扫描算出什么 | 得到 $\nabla J \in \mathbb{R}^P$ 需要的扫描数 | 激活内存 | 每步总 FLOPs（$P = 203{,}530$） |
|:--|:--|--:|:--|--:|
| **有限差分** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | $1$ 个标量方向导数 | $P$（中心差分 $2P$） | $O(nh)$（无缓存） | 约 $203{,}530\times$ 前向（约 $4 \times 10^{10}$） |
| **前向模式**（播 $\dot{w}_i = 1$） | 1 个权重的切向 $\partial (\cdot) / \partial w_i$ | $P$ 次前向扫描 | $O(nh)$（无缓存） | 约 $203{,}530\times$ 前向 |
| **反向模式（反向传播）**（播 $\bar{J} = 1$） | **全部**权重的伴随 $\partial J / \partial (\cdot)$ | **1 次反向扫描** | **缓存 $O(nKh)$** | **约 $3\times$ 前向（约 $6 \times 10^5$）** |

::: {.d2l-note}
对多输入的标量输出（$P \gg 1$），反向模式是 $O(1)$ 次扫描；前向模式只有在输出数超过输入数（$q \gg P$）时才更优。
:::
:::

::: {.slide title="概念自查：形状、内存缩放与雅可比"}
[检查]{.kicker}

检验你对反向传播机制与系统缩放的掌握：

1. **外积和：** 在批量 $n = 256$ 的 Fashion-MNIST MLP 中，$\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ 的形状是 $(784, 256) \times (256, 256) = (784, 256)$。写成对样本 $i = 1, \ldots, 256$ 的和，每个样本贡献什么秩 1 矩阵？
2. **10 层激活内存：** 若把 MLP 加深到 $10$ 个宽度 $256$ 的隐藏层（$n = 256$），训练每个小批量要缓存多少 MB 的 `float32` 激活？对参数内存呢？
3. **为何不构造完整雅可比：** 若显式物化 $(n, q, h, q) = (256, 10, 256, 10)$ 形状的 4D 张量 $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$，要占多少 `float32` 内存？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **外积之和：** $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$，其中 $\mathbf{x}_i \in \mathbb{R}^{784}$ 是样本 $i$ 的输入，$\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ 是其预激活梯度。
2. **深度 10 处的内存：** $\mathbf{X}$（$200{,}704$）+ $10 \times \mathbf{H}^{(k)}$（$10 \times 65{,}536$）+ $\hat{\mathbf{Y}}$（$2{,}560$）$= 858{,}624$ 个浮点 $\approx 3.43\textrm{ MB}$（超过 $795{,}658$ 个参数的约 $3.18\textrm{ MB}$）。
3. **完整雅可比的爆炸：** 仅这个小的输出层就要 $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$。向量—雅可比积把 $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ 直接收缩成 $256 \times 10$（$10\textrm{ KB}$）。
:::
:::

::: {.slide title="小结：多层感知机中的反向传播"}
[要点]{.kicker}

| 前向运算 | 缓存张量 | 反向参数梯度 | 反向输入梯度 | FLOP / 内存缩放 |
|:--|:--|:--|:--|:--|
| **线性 $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | $2 \times n d h$ 次反向乘加 |
| **广播偏置 $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | 无 | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$（行和） | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | $O(nh)$ 求和；无额外缓存 |
| **激活 $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$（ReLU 用 $\mathbf{H}$ 即可） | 无 | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | $O(nh)$ 逐元素；$\phi' = 0$ 即死 |
| **权重衰减 $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | 给 $\frac{\partial J}{\partial \mathbf{W}}$ 加 $+\lambda\mathbf{W}$ | — | DAG 分支处对入梯度求和 |
| **完整 $K$ 层 MLP 扫描** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | 1 次反向扫描算出全部 $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ | 传播 $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ | 约 $2\times$ 前向 FLOPs；$O(nKh)$ 内存 |
:::

