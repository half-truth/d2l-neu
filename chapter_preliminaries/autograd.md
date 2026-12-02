```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 自动微分
:label:`sec_autograd`

在 :numref:`sec_calculus` 中，手工推导两参数线形模型的梯度 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ 还算直接；但要跨几十层、数十亿个参数这样做就毫无希望了。现代深度学习框架通过*自动微分*（*autograd*）将其自动化：当程序计算出一个标量损失时，框架会把基本运算追踪进一张*计算图*，并反向遍历该图（*反向传播*），机械地应用链式法则。值得注意的是，无论模型有两个参数还是十亿个参数，一次反向扫描都能以仅约为前向传播开销的常数倍，计算出关于*全部*参数的精确梯度。

```{.python .input #autograd-automatic-differentiation}
%%tab mxnet
from mxnet import autograd, np as mnp, npx
npx.set_np()
```

```{.python .input #autograd-automatic-differentiation}
%%tab pytorch
import torch
```

```{.python .input #autograd-automatic-differentiation}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #autograd-automatic-differentiation}
%%tab jax
import jax
from jax import numpy as jnp
```

## 计算梯度

### 前向传播

我们先沿用 :numref:`sec_calculus` 的线形模型 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，在 $\mathbf{w} = (1, 0)$ 处用框架张量搭建它，只写前向传播：

```{.python .input #autograd-a-simple-function-1}
%%tab mxnet
X = mnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = mnp.array([1.0, 1.0, 0.0])
w = mnp.array([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()
```

```{.python .input #autograd-a-simple-function-1}
%%tab pytorch
X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = torch.tensor([1.0, 1.0, 0.0])
w = torch.tensor([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()
```

```{.python .input #autograd-a-simple-function-1}
%%tab tensorflow
X = tf.constant([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = tf.constant([1.0, 1.0, 0.0])
w = tf.constant([1.0, 0.0])

def loss(w):
    return tf.reduce_sum((tf.linalg.matvec(X, w) - y) ** 2)
```

```{.python .input #autograd-a-simple-function-1}
%%tab jax
X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = jnp.array([1.0, 1.0, 0.0])
w = jnp.array([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()
```

:begin_tab:`mxnet, pytorch, tensorflow`
由于记录运算并保存中间激活会消耗内存，框架只跟踪依赖于被显式标记为需要梯度的参数的运算。
:end_tab:

:begin_tab:`mxnet`
调用 `w.attach_grad()` 会把 `w` 标记为需要梯度跟踪，并为其分配梯度缓冲区 `w.grad`（初始化为零）：
:end_tab:

:begin_tab:`pytorch`
调用 `w.requires_grad_(True)` 就地标记 `w`，使 PyTorch 跟踪涉及 `w` 的运算，并把所得梯度存入 `w.grad`：
:end_tab:

:begin_tab:`tensorflow`
把 `w` 包装进 `tf.Variable` 会把它标记为可训练参数，梯度带会自动监视它：
:end_tab:

```{.python .input #autograd-a-simple-function-2}
%%tab mxnet
w.attach_grad()
w.grad
```

```{.python .input #autograd-a-simple-function-2}
%%tab pytorch
w.requires_grad_(True)
```

```{.python .input #autograd-a-simple-function-2}
%%tab tensorflow
w = tf.Variable(w)
```

:begin_tab:`mxnet`
现在我们在 `with autograd.record():` 块内求值 `L = loss(w)`，让 MXNet 记录连接 `w` 与 `L` 的运算：
:end_tab:

:begin_tab:`pytorch`
现在我们求值 `L = loss(w)`，PyTorch 会自动记录连接 `w` 与 `L` 的运算序列：
:end_tab:

:begin_tab:`tensorflow`
现在我们在 `with tf.GradientTape() as t:` 块内求值 `L = loss(w)`，让 TensorFlow 把连接 `w` 与 `L` 的运算记录到带子 `t` 上：
:end_tab:

:begin_tab:`jax`
JAX 采用纯函数式的方式：数组不携带可变的梯度缓冲区，因此单独求值 `loss(w)` 只会运行普通的数组运算并返回 `1.0`。相反，`jax.grad(loss)` 会在下面我们求导时追踪 `loss`：
:end_tab:

```{.python .input #autograd-a-simple-function-3}
%%tab mxnet
with autograd.record():  # record the operations that compute the loss
    L = loss(w)
L
```

```{.python .input #autograd-a-simple-function-3}
%%tab pytorch
L = loss(w)
L
```

```{.python .input #autograd-a-simple-function-3}
%%tab tensorflow
with tf.GradientTape() as t:  # record the operations on the tape t
    L = loss(w)
L
```

```{.python .input #autograd-a-simple-function-3}
%%tab jax
loss(w)
```

:begin_tab:`pytorch`
注意 `L` 上的 `grad_fn=<SumBackward0>`，它记录了计算图中的最后一个运算。
:end_tab:

记录下的轨迹构成 :numref:`fig_autograd_graph` 所示的*计算图*，把损失分解为四个基本运算：$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$、$\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$、$\mathbf{s} = \mathbf{r} \odot \mathbf{r}$ 与 $L = \sum_i s_i$。

![$L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 在 $\mathbf{w} = (1, 0)$ 处的计算图，$\mathbf{w}$ 及由它算出的每个值各有一个节点；常数 $\mathbf{X}$ 与 $\mathbf{y}$ 不画出，$\mathbf{r} \odot \mathbf{r}$ 即逐元素平方。每个节点显示其值（黑色）和 $L$ 对它的梯度（红色）。前向传播（蓝色）从左到右；反向传播（红色）从 $L$ 处的 $1$ 出发，自右向左应用每个运算的局部法则。](../img/autograd-comp-graph.svg)
:label:`fig_autograd_graph`

### 反向传播

触发反向传播会把敏感度从输出端的 $\partial L/\partial L = 1$ 出发，经由每个节点的局部求导规则传回 $\mathbf{w}$，

$$\nabla_{\mathbf{s}} L = \mathbf{1} \to \nabla_{\mathbf{r}} L = 2\mathbf{r} \to \nabla_{\hat{\mathbf{y}}} L = 2\mathbf{r} \to \nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}),$$

复现出 $(2, 4)$：

:begin_tab:`mxnet, pytorch`
`L.backward()` 运行反向传播，并把梯度存入 `w.grad`。
:end_tab:

:begin_tab:`tensorflow`
`t.gradient(L, w)` 从带子 `t` 计算 `L` 关于 `w` 的梯度。
:end_tab:

:begin_tab:`jax`
`jax.grad(loss)(w)` 在 `w` 处求值梯度函数。
:end_tab:

```{.python .input #autograd-a-simple-function-4}
%%tab mxnet
L.backward()
w.grad
```

```{.python .input #autograd-a-simple-function-4}
%%tab pytorch
L.backward()
w.grad
```

```{.python .input #autograd-a-simple-function-4}
%%tab tensorflow
t.gradient(L, w)
```

```{.python .input #autograd-a-simple-function-4}
%%tab jax
jax.grad(loss)(w)
```

由于局部反向规则需要前向传播的中间激活（如 $\mathbf{r}$ 与 $\mathbf{X}$），训练消耗的内存远多于推理（:numref:`fig_autograd_memory`）。

![穿过输出为 $\mathbf{h}_1, \ldots, \mathbf{h}_4$ 的四层时前向传播的内存占用。(a) 跟踪梯度时，每个输出都被保留，因为反向传播（红色）会用到它。(b) 不跟踪时（如推理期间），一旦下一层用完某个输出，就可以立即释放。](../img/autograd-activation-memory.svg)
:label:`fig_autograd_memory`

### 重复的反向传播

在同一个参数向量 $\mathbf{w}$ 上第二次求值梯度会发生什么？

:begin_tab:`jax`
由于 `jax.grad(loss)(w)` 是纯函数，每次调用都返回新数组、不在 `w` 上存储任何状态，重复调用总是返回 `(2, 4)` 且无副作用；若要跨微批次累积梯度，只需显式把返回的数组相加。
:end_tab:

```{.python .input #autograd-a-simple-function-6}
%%tab mxnet
with autograd.record():
    L = loss(w)
L.backward()
w.grad  # overwritten by the new gradient
```

```{.python .input #autograd-a-simple-function-6}
%%tab pytorch
L = loss(w)
L.backward()
w.grad  # the new gradient was added to the old one
```

```{.python .input #autograd-a-simple-function-6}
%%tab tensorflow
with tf.GradientTape() as t:
    L = loss(w)
t.gradient(L, w)  # a new tensor; nothing is stored in w
```

:begin_tab:`mxnet`
MXNet 默认在每次新的反向传播时覆写 `w.grad`，再次返回 `(2, 4)`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，`w.grad` 变成 `(4, 8)`，因为 PyTorch 默认把每个新梯度*累加*进 `w.grad`，这使得跨微批次或多损失项求和梯度很方便。在标准训练循环中，下一步之前务必用 `w.grad.zero_()` 清空缓冲区。
:end_tab:

:begin_tab:`tensorflow`
`t.gradient(L, w)` 返回一个新张量而不在 `w` 上存储状态，因此再次得到 `(2, 4)`；若要跨微批次累积梯度，请显式把返回的张量相加。
:end_tab:

### 向量值函数

当某个运算从 $n$ 个输入 $\mathbf{x} \in \mathbb{R}^n$ 产生 $m$ 个输出 $\mathbf{u} \in \mathbb{R}^m$（雅可比为 $m \times n$ 的 $\mathbf{J}$）时，以权重向量 $\mathbf{v} \in \mathbb{R}^m$ 播种的逆向传播会计算转置的*向量–雅可比积* $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$，而无需实际生成 $\mathbf{J}$。在逐样本平方误差 $(r_1^2, r_2^2, r_3^2)$ 上传入 $\mathbf{v} = \mathbf{1}$，即对其求和求导：

:begin_tab:`mxnet`
`losses.backward(v)` 接受 $\mathbf{v}$（省略时默认为 $\mathbf{1}$）。
:end_tab:

:begin_tab:`pytorch`
对非标量张量调用 `backward()` 需要通过 `gradient=torch.ones(3)` 显式传入 $\mathbf{v}$（等价于 `losses.sum().backward()`）。
:end_tab:

:begin_tab:`tensorflow`
`t.gradient` 通过 `output_gradients` 接受 $\mathbf{v}$（省略时默认为 $\mathbf{1}$）。
:end_tab:

:begin_tab:`jax`
`jax.vjp(losses, w)` 返回前向值和一个把 $\mathbf{v}$ 映射到 $(\mathbf{J}^\top\mathbf{v},)$ 的函数。
:end_tab:

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab mxnet
with autograd.record():
    losses = (X @ w - y) ** 2  # one loss per example
losses.backward(mnp.ones(3))  # v = 1: differentiates losses.sum()
w.grad
```

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab pytorch
w.grad.zero_()
losses = (X @ w - y) ** 2  # one loss per example
losses.backward(gradient=torch.ones(3))  # = losses.sum().backward()
w.grad
```

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab tensorflow
with tf.GradientTape() as t:
    losses = (tf.linalg.matvec(X, w) - y) ** 2  # per-example losses
t.gradient(losses, w, output_gradients=tf.ones(3))  # v = 1
```

```{.python .input #autograd-backward-for-non-scalar-variables}
%%tab jax
def losses(w):
    return (X @ w - y) ** 2  # one loss per example

_, vjp = jax.vjp(losses, w)  # vjp maps v to J^T v
vjp(jnp.ones(3))[0]  # v = 1
```

## 控制计算图

### 分离值

*分离*（detach）一个张量会得到数值相同、但与计算图中祖先断开链接的视图或副本，因此反向传播会把它当作常数处理。考虑在 $\mathbf{x} = (0, 1, 2, 3)$ 上的 $u = x^2$ 与 $z = u x$（:numref:`fig_autograd_detach`）：当 $u$ 保持连接时，梯度沿两条路径流动，给出 $\partial z/\partial x = 3x^2`；当 $u` 被分离为 `c` 时，对 $z = c x$ 求导会把 `c` 当作常数，得到 $\partial z/\partial x = c = x^2$（当网络计算自己的自举目标时——如深度 Q 学习（:numref:`sec_dqn`）——这一点至关重要）。

![乘积 $z = ux$（其中 $u = x^2$）：(a) 保持连接；(b) 已分离。蓝色箭头是前向传播的运算；红色箭头是反向传播，并标注了它所乘的局部导数。分离 $u$ 会创建一个值相同、但与 $x$ 无连接的常数 $c$。](../img/autograd-detach.svg)
:label:`fig_autograd_detach`

:begin_tab:`mxnet, pytorch`
`u.detach()` 返回一个共享 `u` 的值、但剥离了其历史的张量。
:end_tab:

:begin_tab:`tensorflow`
`tf.stop_gradient(u)` 让 `u` 向前传递，同时阻断反向梯度。
:end_tab:

:begin_tab:`jax`
`jax.lax.stop_gradient(u)` 在被微分的函数内部阻断梯度。
:end_tab:

```{.python .input #autograd-detaching-computation-1}
%%tab mxnet
x = mnp.arange(4.0)
x.attach_grad()
with autograd.record():
    u = x * x
    c = u.detach()  # values of u, no history
    z = c * x
z.backward()
x.grad
```

```{.python .input #autograd-detaching-computation-1}
%%tab pytorch
x = torch.arange(4.0, requires_grad=True)
u = x * x
c = u.detach()  # values of u, no history
z = c * x
z.sum().backward()
x.grad
```

```{.python .input #autograd-detaching-computation-1}
%%tab tensorflow
x = tf.Variable(tf.range(4.0))
with tf.GradientTape() as t:
    u = x * x
    c = tf.stop_gradient(u)  # values of u, no history
    z = c * x
t.gradient(z, x)
```

```{.python .input #autograd-detaching-computation-1}
%%tab jax
x = jnp.arange(4.0)

def z(x):
    u = x * x
    c = jax.lax.stop_gradient(u)  # values of u, no history
    return c * x

jax.grad(lambda x: z(x).sum())(x)
```

相比之下，如果直接计算 `z = u * x` 而不分离 `u`，反向传播会流过 $z = x^3$ 的两个因子，返回 $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$：

```{.python .input #autograd-detaching-computation-2}
%%tab mxnet
with autograd.record():
    u = x * x
    z = u * x
z.backward()
x.grad
```

```{.python .input #autograd-detaching-computation-2}
%%tab pytorch
x.grad.zero_()
z = u * x
z.sum().backward()
x.grad
```

```{.python .input #autograd-detaching-computation-2}
%%tab tensorflow
with tf.GradientTape() as t:
    u = x * x
    z = u * x
t.gradient(z, x)
```

```{.python .input #autograd-detaching-computation-2}
%%tab jax
jax.grad(lambda x: (x * x * x).sum())(x)
```

### 关闭梯度跟踪

在验证、推理或参数更新 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ 期间，我们关闭梯度跟踪，使这些运算不被记录到损失的计算图中：

:begin_tab:`mxnet`
`autograd.record()` 之外的代码不会被记录；`w[:] = ...` 就地更新 `w` 并保留 `w.grad`。
:end_tab:

:begin_tab:`pytorch`
`with torch.no_grad():` 会禁用跟踪（在就地修改带 `requires_grad=True` 的叶子张量时必需）。
:end_tab:

:begin_tab:`tensorflow`
`tf.GradientTape` 之外的代码不会被记录；`w.assign_sub(...)` 就地更新 `w`。
:end_tab:

:begin_tab:`jax`
在 `jax.grad` 之外，数组运算不被追踪。
:end_tab:

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab mxnet
w[:] = w - 0.1 * w.grad  # outside autograd.record(): not recorded
w, loss(w)
```

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab pytorch
with torch.no_grad():  # nothing in this block is recorded
    w -= 0.1 * w.grad
    L = loss(w)
w, L
```

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab tensorflow
with tf.GradientTape() as t:
    L = loss(w)
w.assign_sub(0.1 * t.gradient(L, w))  # outside the tape
w.numpy(), round(float(loss(w)), 4)
```

```{.python .input #autograd-turning-off-gradient-tracking-1}
%%tab jax
w = w - 0.1 * jax.grad(loss)(w)
w, loss(w)
```

与 :numref:`sec_calculus` 中一样，一步 $\eta = 0.1$ 的更新把 $\mathbf{w}$ 从 $(1, 0)$ 移到 $(0.8, -0.4)$，把损失从 $1$ 降到 $0.4$。

## 对程序求导

### 控制流
:label:`subsec_autograd_control_flow`

自动微分记录的是在给定输入上*实际执行的*基本运算序列，因此它可以直接对包含数据相关的 `while` 循环和 `if`/`else` 分支的 Python 函数求导：

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab mxnet
def f(a):
    b = a * 2
    while mnp.linalg.norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab pytorch
def f(a):
    b = a * 2
    while torch.linalg.vector_norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab tensorflow
def f(a):
    b = a * 2
    while tf.norm(b) < 1000:
        b = b * 2
    if tf.reduce_sum(b) > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```{.python .input #autograd-gradients-and-python-control-flow-1}
%%tab jax
def f(a):
    b = a * 2
    while jnp.linalg.norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

对任意非零标量 $a$（$a = 0$ 时 `while` 循环永不终止），`f(a)` 执行固定次数的乘 $2$ 运算（可能还有乘 $100$），因此 `f(a) = k * a` 是分段线性的，局部斜率 $k = f(a)/a`（:numref:`fig_autograd_dynamic`）。具体来说，$a = 0.3` 翻倍 $12$ 次达到 $0.3 \times 2^{12} = 1228.8 \ge 1000`，走正分支（$k = 2^{12} = 4096`）；而 $a = -0.75` 翻倍 $11$ 次到 $-1536$，走 `else` 分支（$k = 100 \times 2^{11} = 204{,}800$）。自动微分恢复出两种斜率：

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab mxnet
for value in (0.3, -0.75):
    a = mnp.array(value)
    a.attach_grad()
    with autograd.record():
        fa = f(a)
    fa.backward()
    print(f'a = {value:5.2f}   f(a) / a = {float(fa) / value:6.0f}   '
          f'gradient = {float(a.grad):6.0f}')
```

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab pytorch
for value in (0.3, -0.75):
    a = torch.tensor(value, requires_grad=True)
    fa = f(a)
    fa.backward()
    print(f'a = {value:5.2f}   f(a) / a = {fa.item() / value:6.0f}   '
          f'gradient = {a.grad.item():6.0f}')
```

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab tensorflow
for value in (0.3, -0.75):
    a = tf.Variable(value)
    with tf.GradientTape() as t:
        fa = f(a)
    print(f'a = {value:5.2f}   f(a) / a = {float(fa) / value:6.0f}   '
          f'gradient = {float(t.gradient(fa, a)):6.0f}')
```

```{.python .input #autograd-gradients-and-python-control-flow-2}
%%tab jax
for value in (0.3, -0.75):
    a = jnp.array(value)
    print(f'a = {value:5.2f}   f(a) / a = {f(a) / a:6.0f}   '
          f'gradient = {jax.grad(f)(a):6.0f}')
```

![`f` 为两个输入记录的计算图。对 $a = 0.3$，`f` 将 $a$ 翻倍 $12$ 次并走第一个分支；对 $a = -0.75$，它将 $a$ 翻倍 $11$ 次并走第二个分支。每个图对 $a$ 都是线性的，且各有自己的斜率。](../img/autograd-dynamic.svg)
:label:`fig_autograd_dynamic`

请记住，自动微分求导的是*实际执行的轨迹*而非抽象的数学函数：在循环次数跳变的阈值点上，$f(a)$ 是不连续的，而自动微分返回的只是实际运行的那个分支的斜率。

## 正向模式与反向模式
:label:`subsec_autograd_fwd_rev`

对于以 $m \times n$ 雅可比 $\mathbf{J}$ 定义的映射 $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$，链式法则可以沿任一方向遍历（:numref:`fig_autograd_fwd_rev`；见 :citet:`Wengert.1964,Linnainmaa.1970` 与 :numref:`sec_mdl-matrix-calculus-autodiff`）：

* **反向模式（向量–雅可比积，VJP）：** 从输出端以 $\mathbf{v} \in \mathbb{R}^m$ 播种的逆向扫描计算 $\mathbf{J}^\top \mathbf{v}$；以第 $j^\textrm{th}$ 个标准基向量 $\mathbf{v} = \mathbf{e}_j$ 播种即提取 $\mathbf{J}$ 的第 $j$ 行（完整雅可比需 $m$ 次扫描）。
* **正向模式（雅可比–向量积，JVP）：** 从输入端以切向量 $\mathbf{d} \in \mathbb{R}^n$ 播种的正向扫描让导数随值一起向前传播，计算 $\mathbf{J}\mathbf{d}$；以 $\mathbf{d} = \mathbf{e}_i$ 播种即提取 $\mathbf{J}$ 的第 $i$ 列（完整雅可比需 $n$ 次扫描，且有常数 $2\times$ 的内存开销）。

![填满一个有 $n$ 个输入、$m$ 个输出的函数的 $m \times n$ 雅可比 $\mathbf{J}$ 的两种方式：(a) 正向模式，共 $n$ 次扫描；(b) 反向模式，共 $m$ 次扫描。](../img/autograd-fwd-vs-rev.svg)
:label:`fig_autograd_fwd_rev`

:begin_tab:`mxnet`
MXNet 仅实现反向模式自动微分。
:end_tab:

:begin_tab:`pytorch`
PyTorch 提供 `torch.func.vjp`、`torch.func.jvp`、`torch.func.jacrev` 与 `torch.func.jacfwd`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 提供 `GradientTape.jacobian`（反向模式）与 `tf.autodiff.ForwardAccumulator`（正向模式）。
:end_tab:

:begin_tab:`jax`
JAX 提供 `jax.vjp`、`jax.jvp`、`jax.jacrev` 与 `jax.jacfwd`。
:end_tab:

标量损失函数有 $m = 1$ 个输出和 $n$ 个参数，其雅可比是单行 $\nabla_{\mathbf{w}} L^\top$。反向模式（*反向传播*）在*一次扫描*中算出梯度的全部 $n$ 个分量，而正向模式需要 $n$ 次扫描——这解释了为什么反向模式在训练深度网络中如此普遍。

## 小结

自动微分把前向传播的基本运算追踪进计算图，并反向应用局部求导规则来计算精确梯度，在无需手写导数代码的情况下在我们的线形模型上复现出 $\nabla_{\mathbf{w}} L = (2, 4)$。分离中间值会切断其历史，使反向传播把它当作常数；关闭梯度跟踪则让参数更新和推理求值不进入计算图，并避免缓存前向激活。由于计算图记录的是在给定输入上实际执行的运算，自动微分可以无缝地对 Python 循环和条件分支求导。最后，一次正向模式扫描计算雅可比–向量积 $\mathbf{J}\mathbf{d}$（每个基种子一列），而一次反向模式扫描计算向量–雅可比积 $\mathbf{J}^\top\mathbf{v}$（每个基种子一行），因此对标量损失（$m = 1$），单次反向扫描即得整个 $n$ 参数梯度。

## 练习

:begin_tab:`mxnet`
1. [code] **分离的中间值。** 设 `u = x * x`、`c = u.detach()`，
   并考虑 `z = c * c`、`z = u * c` 与 `z = u * u`。对每个 `z`，
   在 `autograd.record()` 作用域内重新计算 `u`、`c`、`z`，
   并调用 `z.backward()`。在运行任何代码之前，预测每次调用的结果，
   包括得到的 `x.grad`。核对预测，并解释
   `z = u * c` 与 `z = u * u` 的梯度之比。

2. [code] **手动更新参数。** 把本节的梯度步改写为
   `w = w - 0.1 * w.grad`（而非 `w[:] = w - 0.1 * w.grad`），
   并检查 `w.grad`。解释重新绑定对 `attach_grad` 分配的
   缓冲区做了什么，预测第二次记录前向传播加
   `backward` 会发生什么，并核对。
:end_tab:

:begin_tab:`pytorch`
1. [code] **分离的中间值。** 设 `u = x * x`、`c = u.detach()`，
   并考虑 `z = c * c`、`z = u * c` 与 `z = u * u`。对每个 `z`，
   重算 `u` 与 `c`，重置 `x.grad`，并对 `z` 的条目之和
   调用 `backward`。在运行任何代码之前，预测每次调用的结果，
   包括得到的 `x.grad`。核对预测，并解释
   `z = u * c` 与 `z = u * u` 的梯度之比。

2. [code] **手动更新参数。** 把本节的梯度步写为
   `w = w - 0.1 * w.grad`（放在 `torch.no_grad()` 之外），并检查
   `w.requires_grad`、`w.grad_fn`、`w.is_leaf` 与 `w.grad`。解释这次更新
   对计算图做了什么，预测第二次前向与反向传播后 `w.grad` 中
   留下什么，并核对。
:end_tab:

:begin_tab:`tensorflow`
1. [code] **分离的中间值。** 在持久的 `tf.GradientTape` `t` 内设
   `u = x * x` 与 `c = tf.stop_gradient(u)`。
   在运行任何代码之前，对在 `t` 内计算的
   `z = c * c`、`z = u * c` 与 `z = u * u` 分别预测 `t.gradient(z, x)`。
   核对预测，并解释 `z = u * c` 与
   `z = u * u` 的结果之比。

2. [code] **手动更新参数。** 把本节的梯度步写为
   `w = w - 0.1 * g`（`g` 是带子返回的梯度），而非用 `assign_sub`，
   并检查 `type(w)`。预测在新带子下对第二次前向传播调用
   `gradient` 的返回值，核对，并解释为什么训练循环要用
   `assign_sub` 来更新变量。
:end_tab:

:begin_tab:`jax`
1. [code] **分离的中间值。** 编写三个关于 `x` 的函数，计算
   `u = x * x` 与 `c = jax.lax.stop_gradient(u)`，分别返回
   `c * c`、`u * c` 与 `u * u`。在运行任何代码之前，
   预测每个结果的条目之和关于 `x` 的梯度。用 `jax.grad`
   核对预测，并解释 `u * c` 与 `u * u` 的结果之比。

2. [code] **手动更新参数。** 设 `w = jnp.arange(4.0)` 与
   `g = lambda x: (w * x).sum()`，它从外围作用域读取 `w`。
   预测 `jax.grad(g)(x)`，核对，并说明 `jax.grad` 关于哪个数组求导。
   然后改写 `g`，使 `jax.grad` 返回 `(w * x).sum()` 关于 `w` 的梯度，
   用它以学习率 0.1 更新一次 `w`，并解释这对 JAX 训练循环
   把参数传给损失函数的方式意味着什么。
:end_tab:

3. [code] **从标量到向量输入。** 把 :numref:`subsec_autograd_control_flow` 中定义的函数 `f` 的标量输入 `a` 换成长为 5 的随机向量，并对 `fa = f(a)` 的条目之和关于 `a` 求导。
    1. 用 `a` 表示 `f(a)`，并给出 `f` 在 `a` 处的雅可比以及 `fa` 条目之和的梯度。
    1. 用自动微分计算该梯度，并检查它是否仍在逐元素意义上等于 `fa / a`。
    1. 描述 `f` 发生跳变的输入 `a` 的集合。该集合的哪一部分在标量输入下没有对应物？

1. [code] **程序与函数。** 自动微分求导的是程序执行的运算，而非程序计算的函数。
    1. 函数 $|x|$ 与 $\sqrt{x^2}$ 相等。用自动微分、以框架的绝对值和平方根分别计算二者在 $x = 0$ 处的导数。从所涉运算的局部导数解释两个结果。两个函数在 $0$ 处都没有导数；哪个结果在训练中危害更大，为什么？
    1. 编写一个对每个输入 $x` 都返回 `$x^2`、但在 `$x = 0` 处的自动导数是 `$1` 而非 `$0$ 的程序。解释为什么自动微分无法察觉这种差别。

1. **二阶导数的代价。** ● :numref:`subsec_autograd_fwd_rev` 中的计数论证把含 $n$ 个参数的标量损失的梯度代价定为一次反向扫描。用同一论证估计完整 Hessian（$n \times n$ 的二阶导数矩阵）的代价以及单个 Hessian–向量积的代价（以函数求值次数为单位）。解释两种代价的差异。

:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/34)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://d2l.discourse.group/t/35)
:end_tab:

:begin_tab:`tensorflow`
[Discussions](https://d2l.discourse.group/t/200)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17970)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.5]{.kicker}

自动微分：计算图、反向模式 AD 与动态程序<br>**正向与反向模式 · 计算图 · VJP · 分离与内存控制 · 动态控制流**
:::
:::

::: {.slide title="对代码求导的三种方式：深度学习为何需要自动微分"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **符号代数：** 表达式指数级膨胀；无法处理 Python 循环和分支。
- **数值有限差分：** 每步需要 $O(n)$ 次前向求值（$10^9$ 次），且相减相消会损失 `float32` 的一半精度。
- **反向模式自动微分：** 沿执行轨迹应用精确的局部 VJP 规则，**一次反向扫描**即算出 $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$。
:::

::: {.col .fig .big}
@fig:autograd-three-methods
:::
:::
:::

::: {.slide title="正向模式 vs. 反向模式 AD：n ≫ m 的不对称性"}
[雅可比与扫描]{.kicker}

::: {.cols .vc}
::: {.col}
对带有 $m \times n$ 雅可比 $\mathbf{J}$（$J_{ji} = \partial f_j / \partial x_i$）的 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$：

- **正向模式（JVP，$\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$）：** 在输入端播种切向量 $\dot{\mathbf{x}} = \mathbf{e}_i$ 并向前传播，每次扫描计算 $\mathbf{J}$ 的**一列**（$n$ 次扫描）。
- **反向模式（VJP，$\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$）：** 在输出端播种伴随向量 $\bar{\mathbf{y}} = \mathbf{e}_j$ 并向后传播，每次扫描计算 $\mathbf{J}$ 的**一行**（$m$ 次扫描）。
- **反向传播为何可扩展：** 标量损失有 $m = 1 \ll n$，因此反向模式在**一次反向传播**中算出 $\nabla_{\mathbf{w}} L$ 的全部 $n$ 个分量。
:::

::: {.col .fig}
@fig:autograd-fwd-vs-rev
:::
:::
:::

::: {.slide title="定义前向传播：从数学损失到代码"}
[前向轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- 在深度学习框架中，我们**只写前向传播**；模型代码中从不出现手写的导数公式。
- **运行示例（§{sec_calculus}）：** 我们的线形模型 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，设计矩阵 $\mathbf{X} \in \mathbb{R}^{3 \times 2}$，目标 $\mathbf{y} = [1, 1, 0]^\top$，在 $\mathbf{w} = [1, 0]^\top$ 处求值。
- `loss(w)` 中的每个基本运算（矩阵–向量积、减法、逐元素平方、求和）都带有自己的局部反向 VJP 规则。
:::

::: {.col}
@autograd-a-simple-function-1
:::
:::
:::

::: {.slide title="选择加入梯度跟踪并记录前向轨迹" except="jax"}
[计算图构建]{.kicker}

::: {.cols .vc}
::: {.col}
- **显式选择加入节省显存：** 框架只为显式标记进行梯度跟踪的参数记录 DAG 节点。

@autograd-a-simple-function-2

@autograd-a-simple-function-3
:::

::: {.col .fig}
@fig:autograd-imperative-vs-functional
:::
:::
:::

::: {.slide title="用 jax.grad 进行函数式求导：纯函数、无可变状态" only="jax"}
[计算图构建]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯函数式变换：** JAX 数组不携带 `.grad` 状态；`jax.grad(loss)` 将 `loss(w)` 变换为返回 $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$ 的纯函数。

@autograd-a-simple-function-3

@autograd-a-simple-function-4
:::

::: {.col .fig}
@fig:autograd-imperative-vs-functional@jax
:::
:::
:::

::: {.slide title="计算图内部：前向值与反向伴随值"}
[反向传播如何工作]{.kicker}

@fig:autograd-comp-graph

::: {.cols}
::: {.col}
- **前向传播（蓝色，左 $\to$ 右）：** 在 $\mathbf{w} = (1, 0)$ 处求值并缓存中间激活：
  - $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$ $\to$ $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$
  - $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$ $\to$ $L = \sum_i s_i = 1$
:::

::: {.col}
- **反向传播（红色，右 $\to$ 左）：** 播种 $\bar{L} = 1$ 并应用每个节点的局部 VJP 规则：
  - $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$
  - $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$
:::
:::
:::

::: {.slide title="执行反向传播并验证解析梯度"}
[反向传播]{.kicker}

::: {.cols .vc}
::: {.col}
- 触发反向传播会以逆拓扑序遍历计算图，恢复出精确的解析梯度 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$。
- **在 $\mathbf{w} = [1, 0]^\top$ 处手工验证：**
  - **残差：** $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$。
  - **反向 VJP：** $\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$.
:::

::: {.col}
@autograd-a-simple-function-4
:::
:::
:::

::: {.slide title="梯度累积：PyTorch 为何默认累加进 .grad" only="pytorch"}
[有状态缓冲区]{.kicker}

::: {.cols .vc}
::: {.col}
- **默认累积（`w.grad += g`）：** 当完整批次超出 GPU 显存时，可以对各微批次的梯度求和。
- **经典 bug：** 在下一步之前忘记 `w.grad.zero_()`，会把新梯度加到陈旧梯度上（`(2, 4) + (2, 4) = (4, 8)`）。

@autograd-a-simple-function-6
:::

::: {.col .fig}
@fig:autograd-grad-accumulation
:::
:::
:::

::: {.slide title="第二次反向传播返回一个全新梯度" only="tensorflow,mxnet"}
[无状态梯度]{.kicker}

- **默认不累积：** 每次反向传播只给出当前损失的梯度，因此第二次传播得到的仍是 $(2, 4)$ 而非 $(4, 8)$。
- 因此**跨微批次累积**意味着需要自己把返回的梯度加起来。

@autograd-a-simple-function-6
:::

::: {.slide title="JAX 中的梯度累积 vs. 纯函数式梯度" only="jax"}
[无状态梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **无存储的梯度状态：** `jax.grad(loss)(w)` 每次调用都返回全新数组，因此没有需要重置的缓冲区，也没有会污染下一步的陈旧梯度。

@autograd-a-simple-function-4
:::
:::
:::

::: {.slide title="非标量输出的反向传播：向量–雅可比积（VJP）"}
[向量输出]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ 求导从不显式生成 $m \times n$ 雅可比；以 $\mathbf{v} \in \mathbb{R}^m$ 播种的反向传播计算 $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$（$\mathbf{v} = \mathbf{1}$ 即对逐样本梯度求和）。

@autograd-backward-for-non-scalar-variables
:::

::: {.col .fig}
@fig:autograd-vjp-seed
:::
:::
:::

::: {.slide title="用 detach 与 stop_gradient 分离子计算图"}
[计算图手术]{.kicker}

::: {.cols .vc}
::: {.col}
- 设 $u = x^2$ 与 $z = u \cdot x = x^3$：
  - **连接（a）：** 梯度沿两条路径流动 $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$。
  - **分离（b）：** `c = u.detach()`（`stop_gradient(u)`）把 $u$ 冻结为常数 $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$。
- **ML 应用场景：** DQN 目标网络、BYOL/SimSiam 教师分支，以及 GAN 判别器更新。
:::

::: {.col .fig .big}
@fig:autograd-detach
:::
:::
:::

::: {.slide title="代码中的分离：比较连接（3x²）与分离（x²）的梯度"}
[分离实践]{.kicker}

::: {.cols}
::: {.col}
- **使用 `detach()` / `stop_gradient()`（`z = c * x`）：**
  在 $\mathbf{x} = [0, 1, 2, 3]^\top$ 处，$c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ 充当常数，给出 $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$：

@autograd-detaching-computation-1
:::

::: {.col}
- **不使用 `detach()`（`z = u * x`）：**
  从 $\mathbf{x}$ 到 $\mathbf{z}$ 的两条路径都携带梯度，给出完整的三次导数 $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$：

@autograd-detaching-computation-2
:::
:::
:::

::: {.slide title="激活内存与关闭梯度跟踪"}
[内存与推理]{.kicker}

::: {.cols .vc}
::: {.col}
- **训练缓存 $O(L)$ 个激活：** 反向 VJP 需要前向中间值（$2\mathbf{r}$ 需要 $\mathbf{r}$，$\mathbf{X}^\top$ 需要 $\mathbf{X}$），把每层的激活都钉在 HBM 里直到反向传播。
- **关闭跟踪的推理：** 立即释放每层的缓冲区（$O(1)$ 深度内存），并让 SGD 步进不进入带子。

@autograd-turning-off-gradient-tracking-1
:::

::: {.col .fig}
@fig:autograd-activation-memory
:::
:::
:::

::: {.slide title="动态控制流：对 Python 循环与分支求导"}
[可微程序]{.kicker}

::: {.cols .vc}
::: {.col}
- **按运行定义的追踪：** 每次前向求值都记录在该具体输入上*实际执行的*基本张量运算的精确序列。
- 考虑 `f(a)`：
  1. 在数据相关的 `while` 循环中反复将 `b` 翻倍，直到 $\|\mathbf{b}\|_2 \ge 1000$（共 $k$ 次翻倍）。
  2. 根据 `b.sum() > 0` 分支，返回 `b` 或 `100 * b`。
- 对任意非零标量输入 $a \neq 0$，执行的轨迹是一串乘法 $f(a) = m \cdot 2^k \cdot a$，其中 $m \in \{1, 100\}$。
:::

::: {.col}
@autograd-gradients-and-python-control-flow-1
:::
:::
:::

::: {.slide title="每条执行轨迹构建自己的计算图并恢复精确斜率"}
[轨迹 vs. 函数]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于 $f(a) = k \cdot a$ 沿每条执行路径都是分段线性的，其导数等于精确斜率 $k = f(a) / a$：
  - $a = 0.3 > 0$：翻倍 $12$ 次（`if` 分支）$\implies k = 2^{12} = 4096$。
  - $a = -0.75 < 0$：翻倍 $11$ 次（`else` 分支）$\implies k = 100 \cdot 2^{11} = 204{,}800$。
- **注意：** 自动微分求导的是*实际执行的轨迹*——在循环次数跳变的阈值处，它返回实际运行的那个分支的斜率。
:::

::: {.col .fig .big}
@fig:autograd-dynamic

@autograd-gradients-and-python-control-flow-2
:::
:::
:::

::: {.slide title="概念检验：激活内存、分离与累积 bug" only="pytorch"}
[检验理解]{.kicker}

预测每种情形下的行为与梯度结果：

1. **忘记重置：** 你评估 3 个微批次并各自调用 `L.backward()`，却没有调用 `w.grad.zero_()`。此时 `w.grad` 中是什么？
2. **分离的分支：** 设 `u = x * x` 与 `c = u.detach()`（或 `stop_gradient(u)`）。对 (a) `z = u * u`、(b) `z = u * c` 与 (c) `z = c * c`，$\nabla_{\mathbf{x}} \sum_i z_i$ 分别是什么？
3. **正向 vs. 反向扫描：** 某物理模拟器把 $n = 3$ 个机翼形状参数映射到 $m = 10^6$ 个网格压力。哪种 AD 模式能更快算出完整的 $10^6 \times 3$ 雅可比，需要多少次扫描？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **全部 3 个微批次梯度之和**（$\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$）。用于微批次梯度累积是有意的；如果你已在微批次 1 和 2 之后执行过优化器步进，这就是 bug。
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**；(b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$**（是 $4\mathbf{x}^3$ 的一半，因为一个因子被冻结）；(c) `z = c * c` 到 `x` 没有活跃路径 $\implies$ **$0$**（或没有 `grad_fn`）。
3. **正向模式（JVP）** 只需 **$n = 3$ 次扫描**（每列一次），而反向模式需要 $m = 10^6$ 次扫描（每行一次）。
:::
:::

::: {.slide title="概念检验：激活内存、分离与累积 bug" except="pytorch"}
[检验理解]{.kicker}

预测每种情形下的行为与梯度结果：

1. **微批次：** 你连续对 3 个微批次运行反向传播。最后一个梯度里是什么？如何把三个梯度都累积起来？
2. **分离的分支：** 设 `u = x * x` 与 `c = u.detach()`（或 `stop_gradient(u)`）。对 (a) `z = u * u`、(b) `z = u * c` 与 (c) `z = c * c`，$\nabla_{\mathbf{x}} \sum_i z_i$ 分别是什么？
3. **正向 vs. 反向扫描：** 某物理模拟器把 $n = 3$ 个机翼形状参数映射到 $m = 10^6$ 个网格压力。哪种 AD 模式能更快算出完整的 $10^6 \times 3$ 雅可比，需要多少次扫描？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **只有第三个微批次的梯度** $\nabla_{\mathbf{w}} L_3$：更早的结果没有被累加，所以需要你自己把三个返回的梯度加起来。
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**；(b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$**（是 $4\mathbf{x}^3$ 的一半，因为一个因子被冻结）；(c) `z = c * c` 到 `x` 没有活跃路径 $\implies$ **$0$**（或没有 `grad_fn`）。
3. **正向模式（JVP）** 只需 **$n = 3$ 次扫描**（每列一次），而反向模式需要 $m = 10^6$ 次扫描（每行一次）。
:::
:::

::: {.slide title="小结：自动微分原语、内存效应与 ML 应用场景" only="pytorch"}
[核心要点]{.kicker}

| 运算 / 概念 | API | 计算图与内存行为 | 主要深度学习用途 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `w.requires_grad_(True)` | 为反向 VJP 在显存中缓存前向激活 | 标准神经网络训练（$O(1)$ 反向扫描） |
| **反向扫描（VJP）** | `L.backward()` or `u.backward(v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **重置 / 累积** | `w.grad.zero_()` (adds `+=` by default) | 决定新梯度是累加到上一个梯度还是替换它 | 微批次梯度累积 vs. 全新的优化器步进 |
| **分离子计算图** | `u.detach()` | 零拷贝常数视图；切断反向边 | RL 目标网络、BYOL/SimSiam 教师分支、GAN 步进 |
| **推理 / No-Grad** | `with torch.no_grad():` | 跳过计算图构建与激活缓存（省 $3\text{--}10\times$ 显存） | 验证循环、生产推理、参数更新 |
:::

::: {.slide title="小结：自动微分原语、内存效应与 ML 应用场景" only="tensorflow"}
[核心要点]{.kicker}

| 运算 / 概念 | API | 计算图与内存行为 | 主要深度学习用途 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `tf.Variable` + `tf.GradientTape()` | 为反向 VJP 在显存中缓存前向激活 | 标准神经网络训练（$O(1)$ 反向扫描） |
| **反向扫描（VJP）** | `t.gradient(L, w)` or `t.gradient(u, w, output_gradients=v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **重置 / 累积** | 无：每次调用返回全新张量 | 决定新梯度是累加到上一个梯度还是替换它 | 微批次梯度累积 vs. 全新的优化器步进 |
| **分离子计算图** | `tf.stop_gradient(u)` | 零拷贝常数视图；切断反向边 | RL 目标网络、BYOL/SimSiam 教师分支、GAN 步进 |
| **推理 / No-Grad** | Outside `GradientTape` | 跳过计算图构建与激活缓存（省 $3\text{--}10\times$ 显存） | 验证循环、生产推理、参数更新 |
:::

::: {.slide title="小结：自动微分原语、内存效应与 ML 应用场景" only="jax"}
[核心要点]{.kicker}

| 运算 / 概念 | API | 计算图与内存行为 | 主要深度学习用途 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `jax.grad(f)` | 为反向 VJP 在显存中缓存前向激活 | 标准神经网络训练（$O(1)$ 反向扫描） |
| **反向扫描（VJP）** | `jax.grad(loss)(w)` or `jax.vjp(f, w)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **重置 / 累积** | 无：每次调用返回全新数组 | 决定新梯度是累加到上一个梯度还是替换它 | 微批次梯度累积 vs. 全新的优化器步进 |
| **分离子计算图** | `jax.lax.stop_gradient(u)` | 零拷贝常数视图；切断反向边 | RL 目标网络、BYOL/SimSiam 教师分支、GAN 步进 |
| **推理 / No-Grad** | Outside `jax.grad` | 跳过计算图构建与激活缓存（省 $3\text{--}10\times$ 显存） | 验证循环、生产推理、参数更新 |
:::

::: {.slide title="小结：自动微分原语、内存效应与 ML 应用场景" only="mxnet"}
[核心要点]{.kicker}

| 运算 / 概念 | API | 计算图与内存行为 | 主要深度学习用途 |
| :--- | :--- | :--- | :--- |
| **选择加入 / 追踪** | `w.attach_grad()` + `autograd.record()` | 为反向 VJP 在显存中缓存前向激活 | 标准神经网络训练（$O(1)$ 反向扫描） |
| **反向扫描（VJP）** | `L.backward()` or `u.backward(v)` | 算出 $\mathbf{J}^\top \mathbf{v}$ 后释放激活缓冲区 | 对标量损失（$m = 1$）或上游向量 $\mathbf{v}$ 做反向传播 |
| **重置 / 累积** | 无：默认覆写 `w.grad` | 决定新梯度是累加到上一个梯度还是替换它 | 微批次梯度累积 vs. 全新的优化器步进 |
| **分离子计算图** | `u.detach()` | 零拷贝常数视图；切断反向边 | RL 目标网络、BYOL/SimSiam 教师分支、GAN 步进 |
| **推理 / No-Grad** | Outside `autograd.record()` | 跳过计算图构建与激活缓存（省 $3\text{--}10\times$ 显存） | 验证循环、生产推理、参数更新 |
:::
