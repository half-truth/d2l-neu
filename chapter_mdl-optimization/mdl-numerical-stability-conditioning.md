# 数值稳定性与条件数
:label:`sec_mdl-numerical-stability-conditioning`

本章到目前为止的每一次计算都是在浮点数下进行的，而我们把这些结果当作精确的实数来
解读。大多数时候，这个方便的虚构是成立的。然而偶尔会出现这样的情况：训练损失变成
`NaN`，或者一个线性求解器返回一个看起来完全合理、实际上错得很离谱的答案。在本节中，
我们追问：什么时候是有限精度算术而非优化算法决定了答案——以及我们能为此做些什么。

两个小例子展示了数值问题到来的两种方式。第一，三个 logits $(1000, 1001, 1002)$
定义了一个再普通不过的 softmax，其概率为 $(0.09, 0.24, 0.67)$。然而，如果我们按
教科书公式原样求值，它会三次返回 `NaN`，即使在双精度（fp64）下也是如此。第二，
`np.linalg.solve` 应用于一个 $12\times12$ 线性方程组时返回的答案偏差达 30%，尽管
它正是另一个方程组的精确解，而那个方程组与给定方程组仅在从小数点后第十七位起有差异。
第一种失败以 `NaN` 损失使训练中断；第二种则悄无声息地蒙混过关。

这两种失败有着根本不同的原因。朴素的 softmax 公式要经过 $e^{1000}$——一个任何标准
浮点格式都装不下的数；而一个从不形成 $e^{1000}$ 的代数等价改写，其精度可达末位少数
几个单位之内。相比之下，那个 $12\times12$ 线性方程组如此敏感，以至于其数据第十六位
上的一个舍入误差就会把解的第一位推移，任何求解器的改写都无法消除这种敏感性。

为了区分这两种情形，我们首先考察计算机如何存储实数，以及每一次舍入引入多大的误差。
接下来，我们改写 softmax 与交叉熵，使它们不再经过格式装不下的数；并改写方差，使其
不再对几乎相等的大数做减法。然后我们引入一个敏感性度量——函数的条件数——它把坏
算法与本质上困难的问题区分开来。最后，我们来看一个线性方程组的条件数如何同时支配
最小二乘求解能保住的位数，以及如 :numref:`sec_mdl-gradient-based-optimization`
所述，梯度下降所需的步数。:numref:`sec_numerics` 展示了现代训练在实践中如何使用
低精度格式，而本节推导的是这些格式中的计算为何成功或失败。

有三个想法比任何单个公式都重要：浮点算术的相对舍入模型、"不稳定算法让良态问题经过
一个病态的中间步骤"这一原则，以及把求解器的解误差与问题敏感性联系起来的那个界。
关于求和顺序与岭回归正则化的小节可以在初读时跳过。

```{.python .input #numerical-stability-conditioning-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #numerical-stability-conditioning-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #numerical-stability-conditioning-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #numerical-stability-conditioning-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-numerical-stability-conditioning-numerical-stability-and-conditioning-1}
#@tab mxnet, tensorflow, jax
import ml_dtypes
from fractions import Fraction
```

```{.python .input #mdl-numerical-stability-conditioning-numerical-stability-and-conditioning-1}
#@tab pytorch
from fractions import Fraction
```

## 浮点算术
:label:`subsec_mdl-floating-point`

### 表示与间距

当我们让计算机存储 $1.1$ 时，它实际存储的是什么？在一个二进制小数点后只保留两个
比特的玩具二进制格式中，这一机制最容易看清。在 $1$ 和 $2$ 之间，这种格式只能容纳
四个值：$(1.00)_2=1$、$(1.01)_2=1.25$、$(1.10)_2=1.5$、$(1.11)_2=1.75$。把这四个
值乘以 2 的幂即可填满其他区间：$2$ 与 $4$ 之间的 $2, 2.5, 3, 3.5$，以及 $0.5$ 与
$1$ 之间的 $0.5, 0.625, 0.75, 0.875$。每个*倍程*（octave）——相邻两个 2 的幂之间
的区间 $[2^e, 2^{e+1})$——恰好容纳四个值，因此相邻两数之间的绝对间距每当数量级翻倍
时也随之翻倍。

落在网格点之间的实数被舍入到最近的网格点：$1.1\mapsto1$（相对误差 $-0.091$）、
$1.3\mapsto1.25$（误差 $-0.038$）、$3.3\mapsto3.5$（误差 $+0.061$）。恰好位于中点
的值是平局，标准算术将平局打破向最后一个比特为 $0$ 的邻点：因此中点 $1.125$ 舍入到
$1$，误差为 $-0.111$。注意没有任何相对误差超过 $1/8$。舍入至多把一个数移动半个
间距，而在每个倍程中，半间距都是该倍程最小值的 $1/8$。
:numref:`fig_mdl-opt-fp-number-line` 在实数轴上勾画了这个网格。

![某个尾数只有两个比特的玩具格式（每个倍程四个值，$\varepsilon_{\mathrm{mach}}=1/4$，最小正规数 $0.25$）下实数轴上的浮点数。每过一个 2 的幂，相邻两数的绝对间距加倍，而相对间距保持在 $\varepsilon_{\mathrm{mach}}$ 附近。在最小正规数之下，次正规数以相同间距一路延续到零；在坐标轴断裂之后，真实格式终止于其上溢阈值（fp16 为 $65504$，fp32 约为 $3.4\times10^{38}$）。](../img/mdl-opt-fp-number-line.svg)
:label:`fig_mdl-opt-fp-number-line`

真实的浮点格式以同样的方式工作，只是比特更多而已。浮点数就是二进制下的科学记数法，
二进制小数点后带有固定预算 $p$ 个二进制数字，

$$
x = (-1)^s \cdot (1.b_1 b_2 \ldots b_p)_2 \cdot 2^{e},
$$
:eqlabel:`eq_mdl-opt-float-format`

由一个符号位 $s$、*尾数*（mantissa，或称 significand）比特
$b_1,\ldots,b_p$，以及一个取自固定范围的整数指数 $e$ 指定。指数决定了该格式可表示
的数量级范围，而尾数决定了它的相对精度。在倍程 $[2^e, 2^{e+1})$ 内，相邻值之间相距
$2^{e-p}$。从 $1$ 到下一个可表示数之间的间隔 $\varepsilon_{\mathrm{mach}}=2^{-p}$
被称为*机器 epsilon*（machine epsilon）；我们的玩具格式有 $p=2$ 且
$\varepsilon_{\mathrm{mach}}=1/4$。

把实数 $x$ 舍入到最近的可表示值，至多使它移动半间距 $2^{e-p-1}$。由于在整个倍程内
$|x|\ge2^e$，相对误差至多为 $2^{-p-1}$。当一个值具有指数在范围内的
:eqref:`eq_mdl-opt-float-format` 形式时，称它为*正规的*（normal）；每个舍入到正规数
的实数 $x$ 都满足

$$
\mathrm{fl}(x) = x\,(1 + \delta), \qquad |\delta| \le u = \tfrac12\,\varepsilon_{\mathrm{mach}} = 2^{-p-1} .
$$
:eqlabel:`eq_mdl-opt-rounding-model`

换句话说，每次舍入对数的扰动至多为 $2^{p+1}$ 分之一：对玩具格式是 $8$ 分之一，对
fp32（$p=23$）约为 1700 万分之一，对 bf16（$p=7$）是 $256$ 分之一。界 $u$ 称为
*单位舍入*（unit roundoff）。标准 IEEE 算术把每个基本运算的结果舍入到最近的可表示
值，因此计算出的和 $x\oplus y$ 等于 $(x+y)(1+\delta)$，其中 $|\delta|\le u$，同样的
保证对 $-$、$\times$ 和 $/$ 也成立
:cite:`IEEE.754.2019,Goldberg.1991`。

这个干净的相对模型有三个例外。大于格式所能容纳的结果会*上溢*（overflow）到
$\infty$。小于最小正规数的结果会*下溢*（underflow），逐级降至*次正规*（subnormal）数，
它们以相同间距填满到零之间的剩余空隙。未定义的运算，如 $0/0$ 或 $\infty/\infty$，
产生 `NaN`。这三者都是绝对尺度上的效应而非相对效应，我们将在把标准格式摆上桌面之后
立即回到它们。

### 格式

深度学习依赖于五种比双精度（fp64）更窄的格式。让我们直接从库里查看每种格式的机器
epsilon $\varepsilon_{\mathrm{mach}}$、最小正规数和最大有限值：

```{.python .input #numerical-stability-conditioning-finfo}
#@tab pytorch
print(f'{"dtype":>14} {"eps":>10} {"smallest normal":>16} {"max":>10}')
for dt in [torch.float16, torch.float32, torch.bfloat16,
           torch.float8_e4m3fn, torch.float8_e5m2]:
    fi = torch.finfo(dt)
    print(f'{str(dt).removeprefix("torch."):>14} {fi.eps:10.3e} '
          f'{fi.smallest_normal:16.3e} {fi.max:10.3e}')
```

```{.python .input #numerical-stability-conditioning-finfo}
#@tab mxnet, tensorflow, jax
print(f'{"dtype":>14} {"eps":>10} {"smallest normal":>16} {"max":>10}')
for dt in [np.float16, np.float32, ml_dtypes.bfloat16,
           ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2]:
    fi = ml_dtypes.finfo(dt)                   # values have dtype dt
    print(f'{np.dtype(dt).name:>14} {float(fi.eps):10.3e} '
          f'{float(fi.smallest_normal):16.3e} {float(fi.max):10.3e}')
```

**fp32** 保留 $p=23$ 个尾数比特（约七位十进制数字），最高可达
$3.4\times10^{38}$。**fp16** 保留 $p=10$ 个比特（约三位十进制数字），但指数范围很
窄：它在 $65504$ 之上上溢，在 $2^{-14}\approx6.1\times10^{-5}$ 之下其值变为次正规。
**bf16**（库中为 `bfloat16`）做了相反的折衷。它保留 fp32 的全部八个指数比特，
从而保持其巨大的动态范围，但代价是只保留
$p=7$ 个尾数比特（$\varepsilon_{\mathrm{mach}}=2^{-7}\approx
0.0078$，大约两到三位十进制数字）。注意常被引用的 bf16 的 $2^{-8}$ 其实是它的单位
舍入 $u=\varepsilon_{\mathrm{mach}}/2$。两种 fp8 格式把这种折衷推得更远：E4M3 保留
三个尾数比特（约一位十进制数字），封顶于 $448$；E5M2 保留两个尾数比特，但带有
fp16 的指数范围。动态范围如此之小，fp8 只有在为每个张量或每块数值搭配单独的缩放
因子时才实用。

因为 bf16 就是一个 fp32 数的最高 16 个比特——同样的符号位、同样的八个指数比特、
前七个尾数比特——把 fp32 转换为 bf16 就相当于把低 16 位舍掉。我们可以直接在原始
比特模式上用整数运算实现这种舍入。被丢弃的 16 位的中点是 `0x8000`，于是我们加上
`0x7FFF`（中点之下一个），若被保留的最低位为 $1$ 再多加一，然后清掉低 16 位。当且
仅当被丢弃部分严格高于中点，或恰好落在中点且被保留位为奇数时，这次进位才会进入
被保留的比特。这就是一行比特操作实现的"舍入到最近、平局取偶"；练习
:exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` 在此之上构造
随机舍入。让我们在一个高于中点的输入和两个精确平局上验证它：

```{.python .input #mdl-numerical-stability-conditioning-formats-1}
def to_bf16(x):
    """Round float32 to the nearest bfloat16, ties to even."""
    bits = np.atleast_1d(np.asarray(x, np.float32)).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)

for x, expected in [(1 + 2**-8 + 2**-10, 1 + 2**-7),   # above the midpoint
                    (1 + 2**-8, 1.0),                  # tie, 1 is even
                    (1 + 3 * 2**-8, 1 + 2**-6)]:       # tie, 1 + 2^-6 is even
    print(f'{x:.8f} -> {to_bf16(x).item():.8f}   (expected {expected:.8f})')
```

如预期，第一个输入位于 $1$ 与 $1+2^{-7}$ 之间的中点上方，向上舍入。第二个恰好落在
该中点上，向下舍入到偶数邻点 $1$；而第三个位于 $1+2^{-7}$ 与 $1+2^{-6}$ 之间的
中点上，向上舍入到偶数邻点 $1+2^{-6}$。接下来，我们在 fp32 中检验同一平局规则，
观察间距如何随数量级增长，并找出每种格式在不上溢的前提下能对其取指数的最大
logit：

```{.python .input #numerical-stability-conditioning-spacing}
eps = np.finfo(np.float32).eps
one = np.float32(1.0)
print('1 + eps   != 1 :', one + eps != one)
print('1 + eps/2 == 1 :', one + np.float32(eps / 2) == one)
print('gap between float32 neighbors at 1    :', np.spacing(one))
print('gap between float32 neighbors at 2^20 :', np.spacing(np.float32(2.0**20)))
for dt in [np.float16, np.float32, np.float64]:
    print(f'{np.dtype(dt).name}: exp(x) overflows for x >',
          f'{np.log(np.finfo(dt).max):.2f}')
```

这里 $1+\varepsilon_{\mathrm{mach}}/2$ 是 $1$ 与其上邻点之间的中点，因此平局取偶
把它送回 $1$。半个间距的最坏情形舍入误差确实会出现，给出相对误差 $u/(1+u)$，恰好
落在界 $|\delta|\le u$ 之内。同时，$2^{20}$ 处的间距是 $1$ 处间距的 $2^{20}$ 倍
（约一百万倍）。最后，末三行精确定位了 $e^x$ 上溢之处：fp16 中在 $11.09$ 之上，
fp32 中在 $88.72$ 之上，fp64 中在 $709.78$ 之上。

### 上溢、下溢与小更新

因为指数函数把加性尺度变成乘性尺度，即使不大的 logits 也可能上溢。在 fp16 中，
上限 $\log 65504\approx11.09$ 落在普通未归一化分类分数的范围之内。

在另一端，$e^{-x}$ 会下溢。低于最小正规数之后，格式沿着次正规数逐级下降——绝对
间距不变但有效位逐个丢失——直到数值一路舍入到 $0$。之后再取 $\log 0$ 就产生
$-\infty$，反向传播充满了 `inf` 或 `NaN`。在 fp16 中，次正规数始于
$2^{-14}\approx6.1\times10^{-5}$ 之下，最小次正规数是 $2^{-24}\approx6\times10^{-8}$，
而低于 $2^{-25}\approx3\times10^{-8}$ 的一切都直接舍入为零。

加法引入了第二个直接关系到训练的绝对阈值。一次梯度更新把权重 $w$ 替换为
$w-\eta g$。若更新量 $\eta g$ 与 $w$ 周围的间距相比很小，和就径直舍回 $w$，更新
消失得无影无踪。

**命题（小更新消失）。** *设 $w>0$ 是一个浮点数，在具有 $p$ 个尾数比特的格式中
$2^e\le w<2^{e+1}$，设 $\Delta$ 为实数。若 $|\Delta|<2^{e-p-1}$，则
$\mathrm{fl}(w+\Delta)=w$，但 $w=2^e$ 且 $\Delta<0$ 的情形除外；在后一情形中，
同样的结论对 $|\Delta|<2^{e-p-2}$ 成立。*

**证明。** 在 $[2^e, 2^{e+1}]$ 中，可表示数相距 $2^{e-p}$，因此 $w$ 的邻点是
$w\pm2^{e-p}$，只是在 $w=2^e$ 之下例外：下一倍程 $[2^{e-1},2^e)$ 开始，间距减半
为 $2^{e-p-1}$。舍入到最近的数返回 $w$，只要 $w+\Delta$ 到 $w$ 的距离比到它一侧
相邻网格点的距离更近——也就是说，只要 $|\Delta|$ 严格小于该间距的一半。
$\blacksquare$

对权重更新 $\Delta=-\eta g$（$2^e<w<2^{e+1}$），命题读作

$$
\mathrm{fl}(w-\eta g)=w \qquad \textrm{whenever } |\eta g|<2^{e-p-1}=u\,2^e .
$$
:eqlabel:`eq_mdl-opt-small-update`

简言之，任何小于约 $u|w|$ 的更新都会丢失。相对模型
:eqref:`eq_mdl-opt-rounding-model` 很好地描述了乘积与商，但当我们把两个数量级悬殊
的数相加时，它掩盖了这个尖锐的绝对截断。

恰好落在 2 的幂上的权重，例如 $w=1$，正落入命题的例外情形：由于 $1$ 之下的间距
减半，增量的消失阈值在 $u$ 之下（如 :numref:`sec_numerics` 所测），而减量在 $u/2$
之下就已消失。因此在 bf16 中，等于 $1$ 的权重忽略任何小于 $2^{-9}\approx0.002$ 的
减量，于是量级为 $1$ 的梯度配上 $10^{-3}$ 的学习率会把权重完全冻结。相应的阈值在
fp16 中为 $2^{-12}\approx2.4\times10^{-4}$，在 fp32 中为
$2^{-25}\approx3\times10^{-8}$——这正是混合精度训练要在 fp32 中保留一份主权重
副本的原因。让我们测试跨越这些阈值的更新步（用 fp32 计算 bf16 更新并用 `to_bf16`
舍入）：

```{.python .input #mdl-numerical-stability-conditioning-overflow-underflow-and-small-updates}
one32, one16 = np.float32(1.0), np.float16(1.0)
print('bfloat16: 1 - 1e-3 ->', to_bf16(one32 - np.float32(1e-3)).item())
print('bfloat16: 1 - 2e-3 ->', to_bf16(one32 - np.float32(2e-3)).item())
print('fp16    : 1 - 1e-4 ->', one16 - np.float16(1e-4))
print('fp16    : 1 - 3e-4 ->', one16 - np.float16(3e-4))
print('fp32    : 1 - 1e-3 ->', one32 - np.float32(1e-3))
```

果不其然，$10^{-3}$ 的步长使 bf16 权重卡在 $1$，而 $2\times10^{-3}$ 越过了
$0.00195$ 的阈值，跳到邻点 $1-2^{-8}=0.99609375$。类似地，fp16 吞掉了 $10^{-4}$，
对 $3\times10^{-4}$ 做出响应而步进到 $1-2^{-11}\approx0.9995$，fp32 则保留了完整的
更新。

梯度撞上的则是下溢阈值。在 fp16 中，低于 $6.1\times10^{-5}$ 的梯度损失精度，低于
$3\times10^{-8}$ 的梯度消失为零。在反向传播之前把损失乘以常数因子 $S$，就把每个
梯度放大 $S$ 倍，把它们拉回正规范围；之后在 fp32 中再除以 $S$ 即可恢复真实尺度
（:numref:`subsec_loss_scaling` 讲解了实际工作流，练习
:exref:`ex_mdl-numerical-stability-conditioning-loss-scale-window` 确定了 $S$ 的
可容许窗口）。

*随机舍入*（stochastic rounding）:cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015`
以另一种方式移除了更新丢失的截断。它不是总是舍入到最近的网格点，而是随机向上或
向下舍入，概率选得使存储值的期望等于精确结果。对舍入到最近而言远过之小的更新，
便仍能在许多步上按期望累积
（练习 :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`）。

## 稳定的 Softmax 与交叉熵
:label:`subsec_mdl-stable-softmax`

softmax、log-sum-exp 和交叉熵都要对 logits 取指数，因此这三者都会与我们刚刚算出的
上溢和下溢阈值迎面相撞。为了保持具体，我们在本小节中贯穿一个固定例子：一个二分类
分类器，logits 为 $\mathbf z=(0,t)$，其真实标签是不太可能的类别 $0$。它的概率为
$\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$，它的 log-sum-exp
为 $\log(1+e^t)$，类别 $0$ 的交叉熵损失在 $t$ 很大时为 $\log(1+e^t)\approx t$。这些
输出没有一个极端：即使在 $t=100$ 时，概率是 $3.7\times10^{-44}$ 和 $1$，损失就是
$100$。

### 最大平移

给定 logits $\mathbf z\in\mathbb R^n$，softmax 向量定义为

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}} .
$$

在 $t=100$ 时，直接求值该公式会形成 $e^{100}$，超出 fp32 的上溢上限 $88.72$。第二个
分量变成 `inf/inf`（`NaN`），第一个坍缩为 $1/\infty=0$。注意真实的概率本身在 fp32
中轻松容纳；装不下的只是中间的指数。

幸运的是，分子分母同乘一个正常数 $e^{-c}$ 不改变比值，因此 softmax 是*平移不变
的*（shift-invariant）：

$$
\mathrm{softmax}(\mathbf{z} - c\mathbf{1}) = \mathrm{softmax}(\mathbf{z})
\qquad \textrm{for every } c \in \mathbb{R}.
$$
:eqlabel:`eq_mdl-opt-softmax-shift`

在对数内部从和式中提出 $e^c$，就得到 **log-sum-exp** 的伴生恒等式，
$\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$，即 softmax 分母的对数：

$$
\mathrm{lse}(\mathbf{z}) = c + \log \sum_{j=1}^n e^{z_j - c} .
$$
:eqlabel:`eq_mdl-opt-stable-lse`

两个恒等式都对任意 $c\in\mathbb{R}$ 成立，而取 $c=\max_j z_j$ 使两个计算都安全。
每个平移后的指数 $z_j-c$ 至多为 $0$，因此没有指数会上溢。同时，最大项等于
$e^0=1$，所以和保证落在 $[1,n]$ 内，其对数不可能下溢到 $-\infty$。让我们在 fp32
中的 $(0, 100)$、引言里的 fp64 $(1000, 1001, 1002)$，以及在两个版本都保持有限的
$(0, 10)$ 上测试——在那里它们会返回完全相同的比特吗？

```{.python .input #numerical-stability-conditioning-stable-softmax}
def softmax_naive(z):
    e = np.exp(z)
    return e / e.sum()

def softmax_stable(z):
    e = np.exp(z - z.max())        # shift by the max: largest exponent is 0
    return e / e.sum()

z = np.array([0.0, 100.0], dtype=np.float32)
with np.errstate(over='ignore', invalid='ignore'):
    print('naive  softmax(0, 100):', softmax_naive(z))
print('stable softmax(0, 100):', softmax_stable(z))
z = np.array([1000.0, 1001.0, 1002.0])        # the opening's logits, fp64
with np.errstate(over='ignore', invalid='ignore'):
    print('naive  softmax(1000, 1001, 1002):', softmax_naive(z))
print('stable softmax(1000, 1001, 1002):', softmax_stable(z).round(4))
z = np.array([0.0, 10.0], dtype=np.float32)
a, b = softmax_naive(z), softmax_stable(z)
print('softmax(0, 10), naive minus stable, in ulps:',
      (a - b) / np.spacing(b))
```

在 $t=100$ 时，平移后的 softmax 返回 $(3.8\times10^{-44}, 1)$，即真实的
$3.7\times10^{-44}$ 舍入到还剩五个有效比特的次正规网格上；而直接公式返回 $0$ 和
`NaN`。换用更高精度治不了这个问题：引言中的 logits $(1000, 1001, 1002)$ 即使在
fp64 中也使 $e^{1000}$ 上溢，把直接公式变成三个 `NaN`，而平移版本干净地返回
$(0.09, 0.24, 0.67)$。在 $t=10$ 时，两个公式要么在最后一个比特上一致，要么相差一
两个末位单位（*ulp*），因为实数恒等式并不保证相同的舍入顺序。还有一个边界情形：
最大平移救不了非有限的 logits——如果整行都是 $-\infty$，那么 $c=-\infty$，
$z_j-c$ 无定义。

### Log-Sum-Exp 的界

log-sum-exp 是所有指数族模型（:numref:`sec_mdl-exponential-family`）的对数归一化
因子，而且只差一次减法就是交叉熵损失。平移式 :eqref:`eq_mdl-opt-stable-lse` 立即
告诉我们它与最大 logit 有多接近：

**命题（log-sum-exp 三明治）。** *对每个 $\mathbf{z} \in \mathbb{R}^n$，*

$$
\max_j z_j \;\le\; \mathrm{lse}(\mathbf{z}) \;\le\; \max_j z_j + \log n .
$$

**证明。** 在 :eqref:`eq_mdl-opt-stable-lse` 中取 $c = \max_j z_j$。每个指数
$e^{z_j - c}$ 落在 $(0, 1]$ 内且最大项等于 $1$，因此和落在 $[1, n]$ 内，其对数落在
$[0, \log n]$ 内。加上 $c$ 即得两个界。$\blacksquare$

因此 log-sum-exp 是一个*软最大*。在我们的二分类例子里，
$\mathrm{lse}(0,t)=\log(1+e^t)$ 与 $\max(0,t)$ 相差不超过 $\log 2\approx0.69$，
在两个 logits 打平的 $t=0$ 处取得完整间隔，并随 $|t|$ 增大紧贴最大值
（:numref:`fig_mdl-opt-softplus-max`）。

![Log-sum-exp 作为软最大：$\mathrm{lse}(0,t)=\log(1+e^t)$ 与 $\max(0,t)$ 相差不超过 $\log 2$，对 $n=2$ 取到了三明治界。间隔在两个 logits 打平的 $t=0$ 处达到峰值，并随 $|t|$ 增大而消失。](../img/mdl-opt-softplus-max.svg)
:label:`fig_mdl-opt-softplus-max`

此外，它的梯度就是 softmax 本身，
$\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$。
这就是为什么对标签 $y$，交叉熵对 logits 的梯度化简为
$\mathrm{softmax}(\mathbf z)-\mathbf e_y$；
:numref:`sec_mdl-convexity` 还证明了 log-sum-exp 是凸的。

从平移后的 logit 中减去平移后的 log-sum-exp，就得到 **log-softmax**，直接计算对数
概率而从不形成概率本身：

$$
\log \mathrm{softmax}(\mathbf{z})_i = (z_i - c) - \log \sum_{j=1}^n e^{z_j - c},
\qquad c=\max_j z_j .
$$
:eqlabel:`eq_mdl-opt-log-softmax`

因为我们从不对最终结果取指数，一个很小的概率不会在对数之前就下溢为零。注意
:eqref:`eq_mdl-opt-log-softmax` 中一个微妙的细节：代数等价的形式
$z_i-\mathrm{lse}(\mathbf z)$ 在浮点下明显更差，因为它先形成大数
$\mathrm{lse}=c+\log\sum_j e^{z_j-c}$，再从大数 $z_i$ 中减去它。这种括号方式的差别
有多大？让我们在 fp32 中对 logits $(1000, 1001, 1002)$ 比较两种形式：

```{.python .input #numerical-stability-conditioning-logsumexp}
z = np.array([1000.0, 1001.0, 1002.0], dtype=np.float32)
c = z.max()
s = np.log(np.exp(z - c).sum())           # log sum exp(z - c), in [0, log 3]
with np.errstate(over='ignore'):
    print('naive log(sum(exp(z))):', np.log(np.exp(z).sum()))
lse = c + s
print('lse = c + s           :', lse, '  float32 gap at 1002:', np.spacing(c))
log_p_sub = z - lse                       # forms lse, then subtracts it
log_p = (z - c) - s                       # never forms c + s
print(f'sum of exp(z - lse)    : {np.exp(log_p_sub).sum():.8f}')
print(f'sum of exp((z - c) - s): {np.exp(log_p).sum():.8f}')
```

直接计算上溢为 `inf`——即使在 fp64 中也会如此，因为 $1000>709.78$，这正是引言中
`inf/inf` 变成三个 `NaN` 的原因。平移后的值 $\mathrm{lse}=1002.4076$ 舒适地落在
三明治区间 $[1002, 1002+\log 3]$ 内。更有意思的是，两种 log-softmax 形式不一致：
对 $z_i-\mathrm{lse}$ 取指数得到的概率之和为 $1.0000132$，而
:eqref:`eq_mdl-opt-log-softmax` 之和为 $1.0000000$。

为什么 $z_i-\mathrm{lse}$ 损失了精度？出人意料，减法本身没有造成任何误差。只要两个
浮点数彼此相差不超过两倍，它们的差就是精确可表示的，因为两者都是较小数的间距的
倍数，其差不需要额外的比特（Sterbenz 引理，练习
:exref:`ex_mdl-numerical-stability-conditioning-exact-subtraction`）。

误差更早进入，是在 $\mathrm{lse}$ 被存储的时候。在 $1002$ 附近，fp32 数相距
$2^{-14}\approx6.1\times10^{-5}$，因此真值 $1002.4076060$ 向下舍入
$1.32\times10^{-5}$。于是每个按 $z_i-\mathrm{lse}$ 算出的对数概率都偏高
$1.32\times10^{-5}$，每个得到的概率都被因子 $e^{1.32\times10^{-5}}$ 膨胀，其和超出
$1$ 达 $1.32\times10^{-5}$。指数中的绝对误差在取指数之后变成同量级的相对误差，
减法只是暴露了一个早已存在于其输入中的误差——这是
:numref:`subsec_mdl-catastrophic-cancellation` 的中心主题。

### 从 Logits 计算交叉熵

标签 $y$ 的交叉熵损失就是负的 log-softmax，因此
:eqref:`eq_mdl-opt-log-softmax` 直接由 logits 给出它：

$$
-\log \mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y .
$$
:eqlabel:`eq_mdl-opt-ce-from-logits`

以这种方式计算损失只需要一次稳定的 log-sum-exp 和一次减法，从不形成概率。在我们的
贯穿例子里，类别 $0$ 的损失是 $\mathrm{lse}(0,t)-0=\log(1+e^t)$。如果我们改为先计算
概率，真类概率 $e^{-t}/(1+e^{-t})\approx e^{-t}$ 在 $t>87.3$ 后跌破 fp32 的正规范围，
在 $t=104$ 附近彻底下溢为零，使其负对数变成 $\infty$。让我们用库的内置函数，在
$t=103$ 与 $104$ 跨越这道悬崖的两个点上比较两条路径：

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab mxnet
print('    t  CE from logits    CE via probabilities')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = mnp.array([[0.0, t]])        # the label is class 0, the unlikely one
    from_logits = -npx.log_softmax(logits, axis=1)[0, 0]
    from_probs = -mnp.log(npx.softmax(logits, axis=1))[0, 0]
    print(f'{t:5.0f}  {float(from_logits):15.4f}  {float(from_probs):15.4f}')
```

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab pytorch
print('    t  CE from logits    CE via probabilities')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = torch.tensor([[0.0, t]])
    y = torch.tensor([0])                        # label = the unlikely class
    from_logits = F.cross_entropy(logits, y)
    probs = F.softmax(logits, dim=1)             # stable softmax, then...
    from_probs = -torch.log(probs[0, y])         # ...take the log yourself
    print(f'{t:5.0f}  {from_logits.item():15.4f}  {from_probs.item():15.4f}')
```

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab tensorflow
print('  t  CE from logits  CE via probabilities  Keras from_logits=False')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = tf.constant([[0.0, t]])
    y = tf.constant([0])                         # label = the unlikely class
    from_logits = tf.keras.losses.sparse_categorical_crossentropy(
        y, logits, from_logits=True)[0]
    probs = tf.nn.softmax(logits)                # stable softmax, then...
    from_probs = -tf.math.log(probs[0, 0])       # ...take the log yourself
    keras = tf.keras.losses.sparse_categorical_crossentropy(
        y, probs, from_logits=False)[0]          # Keras on probabilities
    print(f'{t:3.0f}  {float(from_logits):14.4f}  {float(from_probs):20.4f}'
          f'  {float(keras):23.4f}')
```

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab jax
print('    t  CE from logits    CE via probabilities')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = jnp.array([[0.0, t]])
    y = jnp.array([0])                           # label = the unlikely class
    from_logits = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    from_probs = -jnp.log(jax.nn.softmax(logits)[0, 0])
    print(f'{t:5.0f}  {float(from_logits[0]):15.4f}  {float(from_probs):15.4f}')
```

直接从 logits 计算，损失在每一行都等于 $t$，概率路径在 $t=20$ 和 $60$ 时与之吻合。
然而在 $t=103$ 时，概率 $e^{-103}$ 落入次正规范围，接下来发生什么取决于库如何处理
次正规数。

:begin_tab:`mxnet`
MXNet 的指数函数把次正规结果冲刷为 $0$，因此概率变为 $0$，损失在 $t=103$ 与 $104$
都跳到 `inf`。
:end_tab:

:begin_tab:`pytorch`
PyTorch 保留次正规数：$e^{-103}\approx1.32\times2^{-149}$ 舍入到最小的 fp32 次正规
数 $2^{-149}$。只剩下一个有效比特，因此损失读作 $149\log 2=103.2789$——在第一位
小数处就错了，却毫无警告。在 $t=104$ 时，$e^{-104}<2^{-150}$ 舍入为 $0$，损失变成
`inf`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 的 softmax 把次正规数冲刷为零，在 $t=103$ 和 $104$ 都产生 `inf`。最右一列
显示 Keras 掩盖了同一失败而不是发出信号：在 `from_logits=False` 时，它先把概率裁剪
到 $[10^{-7}, 1-10^{-7}]$ 再取对数，对大约 $16$ 以上的每个 $t$ 都返回
$16.1181=-\log 10^{-7}$——一个平坦的损失，因而梯度为零，完全无视模型的 logits。
:end_tab:

:begin_tab:`jax`
XLA 在编译运算时把次正规数冲刷为零，因此概率变为 $0$，损失在 $t=103$ 和 $104$ 都
跳到 `inf`。
:end_tab:

实践要点很简单：把损失、似然和后验留在对数空间里，直到真正需要概率为止。
:numref:`subsec_softmax-implementation-revisited` 的融合损失正因为如此才实现了
:eqref:`eq_mdl-opt-ce-from-logits`，:numref:`sec_mdl-information_theory` 阐释了
交叉熵度量什么，:numref:`sec_mdl-naive_bayes` 则把数百个逐像素对数概率求和以避免
同样的下溢。

## 灾难性抵消
:label:`subsec_mdl-catastrophic-cancellation`

### 函数的条件数
:label:`subsec_mdl-relative-condition-number`

在 fp32 中，在 $x=10^{-8}$ 处求值 $\log(1+x)$ 返回 $0$——相对误差 100%——而库函数
`log1p` 返回 $10^{-8}$。$\log(1+x)$ 在 $x=0$ 附近本质上是难以计算的，还是该公式该
受责备？为了系统地回答这类问题，我们需要一个量来度量函数对其输入误差的放大强度，
而不依赖于任何具体算法。

可微函数 $f$ 在点 $x$（$f(x)\ne0$）处的**相对条件数**，是 $x$ 的小相对扰动转化为
$f(x)$ 的相对扰动的因子。把 $x$ 扰动为 $x(1+\delta)$，输出在一阶近似下变为
$f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$。把变化量除以 $f(x)$，得到放大因子

$$
\kappa_f(x)=\left|\frac{x\,f'(x)}{f(x)}\right| .
$$
:eqlabel:`eq_mdl-opt-kappa-f`

例如，指数函数有 $\kappa_f(x)=|x|$：在 $x=88$ 处，一个单位舍入的输入误差变成输出
中的 $88$ 个单位。这正是我们刚才在 log-softmax 单元中看到的机制：指数中的绝对误差
变成了概率中同量级的相对误差。注意 $\kappa_f$ 是精确数学函数的一阶性质。它对 $f$
如何求值一言不发，并且在 $f(x)=0$ 处失效，因为相对误差在那里没有定义。

减法有两个输入，同样的一阶推理对两者都适用。设 $\hat a=a(1+\delta_a)$ 与
$\hat b=b(1+\delta_b)$ 带有相对误差 $|\delta_a|,|\delta_b|\le u$，并设减法本身是
精确的。那么 $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$，由三角不等式，差的相对
误差被界定为

$$
\frac{|(\hat a-\hat b)-(a-b)|}{|a-b|}
=\frac{|a\delta_a-b\delta_b|}{|a-b|}
\le \frac{|a| + |b|}{|a - b|}\; u .
$$
:eqlabel:`eq_mdl-opt-cancellation-factor`

因子 $(|a|+|b|)/|a-b|$ 就是减法的条件数，只要 $a\approx b$ 它就会爆炸。对两个已经
带有舍入误差的几乎相等的数做减法，称为**灾难性抵消**（catastrophic cancellation）：
准确的高位数字相互抵消，把末位数字中的噪声推成答案的高位数字。作为参考，下表汇总
了几个常见问题的条件数：

| 问题 | $\kappa_f$ | 情形 |
|----|----|----|
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | 当 $a\approx b$ 时很大 |
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | $x=10^{-8}$ 时为 $1.000$，$x=0.5$ 时为 $0.82$ |
| $e^x$ | $\lvert x\rvert$ | 当 $\lvert x\rvert$ 大时很大 |
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | 当 $x\to0$ 时趋于 $2$ |
| $\sqrt x$ | $1/2$ | 恒定 |
| 均值 $m$、离散度 $s$ 的数据的方差 | 至多 $2(1+\lvert m\rvert/s)$ | 下文推导 |

第二行回答了我们的开篇问题：$\log(1+x)$ 在 $x=0$ 附近是完全良态的
（$\kappa_f\approx 1$）。朴素算法 `log(1 + x)` 失败，是因为它绕道经过一个病态的
中间步骤。它先形成 $y=1+x$，再在 $y\approx 1$ 处求 $\log y$，而对数在那里有
$\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$。$1+x$ 的舍入给 $y$ 引入量级 $u$ 的
相对误差，$\log$ 再把它放大 $10^8$ 倍——在 fp32 中超过 100%。相比之下，`log1p`
的写法保证 $1+x$ 的舍入误差从不进入结果；对极小的 $x$，它直接返回 $x$。

这给了我们整节的组织原则：*不稳定算法让一个良态问题绕道经过一个病态的中间步骤。*
每当 $\kappa_f$ 小而计算出的答案很差时，罪在算法，我们应当改写它。每当 $\kappa_f$
本身很大时，任何算法都救不了答案——我们必须改问题本身，这正是
:numref:`subsec_mdl-conditioning-revisited` 的主题。

### 几乎相等的数的减法

让我们用代码验证。下面的单元重复了 $\log(1+x)$ 实验，然后对两个前七位十进制数字
相同的 fp32 数 $1.0002344$ 与 $1.0002341$ 做减法，其真实差为 $3.0\times10^{-7}$：

```{.python .input #numerical-stability-conditioning-log1p}
x = np.float32(1e-8)
print('float32 rounds 1 + x to:', np.float32(1.0) + x)
print('log(1 + x) =', np.log(np.float32(1.0) + x), '   log1p(x) =', np.log1p(x))
a, b = np.float32(1.0002344), np.float32(1.0002341)
print(f'stored a = {float(a):.10f}, b = {float(b):.10f}')
print('a - b =', a - b, '=', (a - b) / np.spacing(np.float32(1.0)), 'ulps of 1')
print('float64: log(1 + 1e-20) =', np.log(1 + 1e-20),
      '  log1p(1e-20) =', np.log1p(1e-20))
```

在 $1$ 和 $2$ 之间，每个 fp32 的差都是 $\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$
的整数倍，而真实差 $3.0\times10^{-7}$ 并不落在那个网格上。减法返回了两个 ulp，即
$2.38\times10^{-7}$（偏小 20%），但它自己依然没有犯任何错误。输入被存储为
$1.0002343655$ 和 $1.0002341270$，单元打印出的正是它们的精确差；误差早已烙进了存储
的输入里。这里抵消因子 :eqref:`eq_mdl-opt-cancellation-factor` 为
$2.0005/(3\times10^{-7})\approx7\times10^6$。乘以 $u\approx6\times10^{-8}$，它允许
高达 $0.4$ 的相对误差，而观测到的 $0.2$ 恰好落在界内。

同样的抵消也出现在 $0$ 附近的 $\log(1+x)$ 与 $e^x-1$ 中（`log1p` 与 `expm1` 可避
开）、$0$ 附近的 $1-\cos x$ 中（改写为 $2\sin^2(x/2)$），以及 $b^2\gg 4|ac|$ 时的
二次公式中（练习
:exref:`ex_mdl-numerical-stability-conditioning-blame`）。在所有这些情形中，一个
代数改写就能去掉出问题的减法。

有限差分是我们无法消除减法、只能妥协的唯一场合。数值梯度检查把自动微分与前向差分
$(f(x+h)-f(x))/h$ 比较。步长 $h$ 应该取得多小？由泰勒定理，数学上的截断误差约为
$\tfrac h2|f''(x)|$，随 $h\to 0$ 缩小。与此同时，每次函数求值带有约 $u|f(x)|$ 的
舍入误差，把两者之差除以 $h$ 把该误差放大到约 $2u|f(x)|/h$，随 $h\to 0$ 爆炸。
总误差在两项平衡处最小，即

$$
h^\star=2\sqrt{\frac{u\,|f(x)|}{|f''(x)|}},
\qquad \textrm{with error about } 2\sqrt{u\,|f(x)f''(x)|} .
$$

因为最优误差以 $\sqrt{u}$ 的尺度缩放，前向差分至多只能保住格式约一半的位数。对
$x=1$ 处的 $f=\sin$，这预言 fp64 中 $h^\star\approx2\times10^{-8}$（误差
$1.8\times10^{-8}$），fp32 中 $h^\star\approx5\times10^{-4}$。让我们在两种格式中把
$h$ 从 $10^{-2}$ 扫到 $10^{-12}$，直接看看这种权衡：

```{.python .input #mdl-numerical-stability-conditioning-subtraction-of-nearly-equal-numbers-1}
print('      h   error in fp64   error in fp32')
for h in 10.0 ** -np.arange(2, 13):
    err = [abs(float((np.sin(t(1) + t(h)) - np.sin(t(1))) / t(h)) - np.cos(1.0))
           for t in (np.float64, np.float32)]  # forward difference of sin at 1
    print(f'{h:7.0e}  {err[0]:14.1e}  {err[1]:14.1e}')
```

在 fp64 中，误差随 $h$ 从 $h=10^{-2}$ 处的 $4\times10^{-3}$（截断主导）线性下降到
$h=10^{-8}$ 附近的约 $10^{-8}$（单个 $h$ 处的精确值随舍入噪声波动），随后当抵消
接管时回升到 $h=10^{-12}$ 处的 $4\times10^{-5}$。在 fp32 中，$h=10^{-3}$ 到
$10^{-4}$ 的甜点区间只留下约三位准确数字；从 $h=10^{-8}$ 往下，$1+h$ 直接舍入为
$1$，使差商为 $0$、误差等于整个导数 $\cos 1=0.54$。这就是数值梯度检查总应在 fp64
中进行的原因。

还要注意，换用更高精度永远治不好抵消——它只是把失败推向更小的输入。前面 `log1p`
单元的最后一行显示，`log(1 + 1e-20)` 在 fp64 中返回 $0$，正如 fp32 在 $10^{-8}$ 处
那样，而 `log1p` 在两者中都保持准确。重新表述表达式才能移除病态的步骤本身
:cite:`Higham.2002`。

### 单趟方差

灾难性抵消也隐藏在看起来完全无辜的公式里。计算样本方差是经典例子——而它直接关系
到深度学习，因为归一化层和数值预处理管线在持续地计算方差。

对均值为 $m$、标准差为 $s$ 的数据 $x_1,\ldots,x_N$，教科书恒等式

$$
\frac1N\sum_{i=1}^N(x_i-m)^2 = \frac1N\sum_{i=1}^N x_i^2 - m^2 ,
$$

诱使我们只累积 $x_i$ 与 $x_i^2$ 的和，在单趟中算出方差。在精确算术中该恒等式无懈
可击；在浮点下它是一个陷阱。每当 $s\ll|m|$，右侧两项都落在 $m^2$ 附近而它们的差是
$s^2$，因此抵消因子 :eqref:`eq_mdl-opt-cancellation-factor` 约为 $2m^2/s^2$。对
$m=10^9$、$s=1$，该因子达到 $2\times10^{18}$——比 fp64 能吸收的 $10^{16}$ 还大两个
数量级。

这种损失中有多大一部分是问题本身所强制的？让我们检查方差的条件数。把每个输入
$x_i$ 扰动相对误差 $\delta_i$（$|\delta_i|\le u$），即用 $x_i+x_i\delta_i$ 替换
$x_i$。方差对 $x_i$ 的导数是 $\tfrac2N(x_i-m)$，因为 $m$ 的连带变化乘上了
$\sum_i(x_i-m)=0$。写出 $x_i=(x_i-m)+m$，方差的一阶变化就是

$$
\frac2N\sum_{i=1}^N(x_i-m)\,x_i\delta_i
=\frac2N\sum_{i=1}^N(x_i-m)^2\delta_i+\frac{2m}N\sum_{i=1}^N(x_i-m)\,\delta_i .
$$

第一项的和至多为 $2s^2 u$。由 Cauchy–Schwarz 不等式，第二项至多为
$2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$。除以 $s^2$ 可知方差的相对条件数至多
为 $2(1+|m|/s)\approx 2|m|/s$，此处约 $2\times10^9$（对高斯数据取
$\delta_i=u\,\mathrm{sign}(x_i-m)$ 得到 $1.6\,|m|/s$）。因此问题本身只允许
$2\times10^9 u\approx 2\times10^{-7}$ 的误差——约七位准确数字。相比之下，朴素的
单趟公式遭受量级为 $(m/s)^2 u$ 的误差：它把条件数*平方*了，正如正规方程将在
:numref:`subsec_mdl-conditioning-revisited` 中把矩阵的条件数平方一样。

稳定的单趟算法把所有偏差保持在 $s$ 的尺度上，而非 $m^2$ 的尺度。
:citet:`Welford.1962` 维护一个运行均值 $m_k$ 和一个*居中*平方和
$M_k = \sum_{i \le k} (x_i - m_k)^2$，从每个新样本相对前一个均值的偏差
$d_k=x_k-m_{k-1}$ 出发同时更新两者：

$$
m_k = m_{k-1} + \frac{d_k}{k},
\qquad
M_k = M_{k-1} + d_k\,(x_k - m_k).
$$
:eqlabel:`eq_mdl-opt-welford`

注意 $M_k$ 更新中的不对称性：它把相对*旧*均值的偏差乘以相对*新*均值的偏差。正是
这种不对称使递推精确：

**命题（Welford 递推）。** *取 $m_0 = M_0 = 0$，则递推
:eqref:`eq_mdl-opt-welford` 对每个 $k \ge 1$ 在精确算术中满足*

$$
m_k = \frac{1}{k} \sum_{i=1}^k x_i,
\qquad
M_k = \sum_{i=1}^k (x_i - m_k)^2 .
$$

**证明。** 均值恒等式 $k\, m_k = (k-1)\, m_{k-1} + x_k$ 直接由第一个递推得出。对
$M_k$，我们对 $k$ 归纳。利用 $m_k - m_{k-1} = d_k/k$ 与 $x_k - m_k = d_k\,(k-1)/k$，
我们把第 $k$ 项拆出，并把前 $k-1$ 项重新居中到 $m_{k-1}$：

$$
\begin{aligned}
\sum_{i=1}^{k} (x_i - m_k)^2
&= \sum_{i=1}^{k-1} \left( (x_i - m_{k-1}) - \tfrac{d_k}{k} \right)^2 + (x_k - m_k)^2 \\
&= M_{k-1} + (k-1)\tfrac{d_k^2}{k^2} + \tfrac{(k-1)^2}{k^2}d_k^2 .
\end{aligned}
$$

交叉项因 $\sum_{i \le k-1} (x_i - m_{k-1}) = 0$ 而消失，归纳假设把第一个和识别为
$M_{k-1}$。合并剩余两项得
$\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$，正是递推所加
的量。$\blacksquare$

证明 Welford 递推在浮点下也保持准确是更难的一步，这里只勾勒直觉（完整分析见
:citet:`Higham.2002`）。乍看之下，Welford 的更新仍在做大数减法，因为 $x_k$ 与
$m_{k-1}$ 都落在 $10^9$ 附近。然而由 Sterbenz 引理，该减法是精确的，且 $x_k$ 是
精确的输入数据，因此 $d_k$ 中唯一的误差来自运行均值——在 $10^5$ 步上至多几十个
ulp（在 $|m|$ 处）。所以每个加入 $M_k$ 的量都是 $s$ 尺度的偏差，更新中的舍入误差
相对于 $s^2$ 而非 $m^2$ 进入。即使均值有一个常量偏移 $\varepsilon$，居中的平方和
也只移动 $N\varepsilon^2$，因为一阶项乘上了 $\sum_i(x_i-m)=0$。实践中，Welford
的误差与问题自身的敏感性相当，$u|m|/s\approx 1.1\times10^{-7}$，而朴素的单趟公式
遭受 $(m/s)^2 u\approx 100$ 的误差。

让我们在 $10^5$ 个均值为 $10^9$、方差为 $1$ 的 fp64 样本上比较三种方法——朴素
单趟、Welford 与两趟参照：

```{.python .input #numerical-stability-conditioning-welford}
rng = np.random.default_rng()
x = 1e9 + rng.normal(0.0, 1.0, size=100_000)    # mean 1e9, variance 1

naive = (x**2).mean() - x.mean()**2             # one pass, cancels
two_pass = ((x - x.mean())**2).mean()           # subtract the mean first

m, M = 0.0, 0.0                                 # Welford: one pass
for k, xk in enumerate(x, start=1):
    d = xk - m
    m += d / k                                  # m_k
    M += d * (xk - m)                           # M_k
welford = M / len(x)

print(f'naive E[x^2] - E[x]^2 : {naive:12.6f}   (= {naive / 128:.0f} x 128)')
print(f'Welford, one pass     : {welford:12.6f}')
print(f'two-pass reference    : {two_pass:12.6f}')
print(f'Welford vs two-pass   : {abs(welford - two_pass) / two_pass:.1e} relative')
print('float64 gap near 1e18 :', np.spacing(1e18))
```

朴素单趟估计恰好是 $128$ 的整数倍（通常是 $0$、$\pm128$ 或 $\pm256$），与真实方差
$1$ 相去甚远，还经常为负。为什么是 $128$？$\frac1N\sum x_i^2$ 与 $m^2$ 都落在
$[2^{59}, 2^{60})$ 内，那里相邻 fp64 数相距 $2^{59-52}=128$，因此它们的差只能是
$128$ 的倍数：我们预言的约 $100$ 的误差被量化到了网格上。另一方面，Welford 递推
与两趟参照至少吻合到七位——常常是八位或九位，因为符号相反的舍入误差在求和中部分
相消。

任何在单趟中累积方差的场合都适用同样的告诫，例如在数据集上计算流式统计。（batch
normalization 为推理维护的运行矩是指数移动平均，
:numref:`sec_batch_norm`，它们不会减去大的运行和。）

### 求和顺序

朴素方差和两趟参照都要对 $10^5$ 个数求和，而在浮点下加法的顺序至关重要。每次加法
引入一个因子 $(1+\delta_k)$，因此在朴素的从左到右求和中，第一项要经历全部 $n-1$
次舍入。在 $u$ 的一阶近似下，从左到右的和满足

$$
\Bigl|\mathrm{fl}\Bigl(\sum_{i=1}^n x_i\Bigr)-\sum_{i=1}^n x_i\Bigr|
\le(n-1)\,u\sum_{i=1}^n|x_i| .
$$

因为早先的项累积了之后每一次加法的舍入误差，最坏情形误差随 $n$ 线性增长。*成对*
求和通过递归地对数组的两半求和来避免这一点，于是每项只经历 $\log_2 n$ 次加法，界
缩小为 $u\log_2 n\sum_i|x_i|$；NumPy 的 `sum` 使用的正是这一思想的分块版本。Kahan
的补偿求和更进一步，用一个运行更正变量携带每次加法的舍入误差，达到与 $n$ 无关的
误差界（练习
:exref:`ex_mdl-numerical-stability-conditioning-summation-error-growth`）。让我们
把 fp32 的 $0.1$（其存储值为 $0.100000001490\ldots$）的 $10^7$ 个副本分别按顺序和
成对相加，成对数组用零填充到 $2^{24}$ 个元素并反复相加相邻对：

```{.python .input #mdl-numerical-stability-conditioning-summation-order}
x = np.full(10_000_000, 0.1, dtype=np.float32)
exact = len(x) * float(x[0])                  # x[0] = 0.100000001490...
s = np.concatenate([x, np.zeros(2**24 - len(x), np.float32)])  # pad to 2^24
while len(s) > 1:                             # pairwise: add neighbors, halve
    s = s[0::2] + s[1::2]
print(f'in order (cumsum): {np.cumsum(x)[-1]:16.4f}')
print(f'pairwise         : {s[0]:16.4f}')
print(f'exact            : {exact:16.4f}')
```

从左到右的和停在 $1{,}087{,}937$——高出近 9%，不过仍在它的界
$(n-1)u\sum_i|x_i|\approx6\times10^5$ 之内。成对求和落在 $1{,}000{,}000$，与精确和
相差不足 $0.015$，远在其界 $u\log_2 n\sum_i|x_i|\approx1.4$ 之内。

从左到右漂移的罪魁与抹掉小权重更新的网格效应是同一个：每个加数都被舍入到当前运行
和的间距。一旦和越过 $2^{19}=524{,}288$，fp32 数相距 $1/16$，于是 $0.1$ 等于
$1.6$ 个格距，每次加法都向上舍入到两个格距 $0.125$——偏大 25%。越过 $2^{20}$ 后
间距加倍到 $1/8$，每个加数又舍入到 $0.125$；更早，在 $2^{17}$ 与 $2^{19}$ 之间，
它曾向下舍入到 $0.09375$。因为浮点加法不满足结合律，跨 GPU 线程的并行归约未必要
在同一设备或同一次运行之间产生完全相同的比特。幸运的是，Welford 递推同样支持成对
归约：练习
:exref:`ex_mdl-numerical-stability-conditioning-pairwise-merge` 中的合并规则把两个
部分和的统计量合并起来，这正是分布式训练中跨设备合并运行矩的方式。

## 条件数
:label:`subsec_mdl-conditioning-revisited`

矩阵的条件数与岭回归的滤波因子在 :numref:`sec_mdl-svd-low-rank` 中已经展开。这里是
新内容：前向误差与后向误差、一个度量后向误差的公式，以及正规方程在位数上的代价。

### 两条近乎平行的直线
:label:`subsec_mdl-two-lines`

到目前为止，计算的答案都是一个数。对一个线性方程组来说，答案是一个向量，
:numref:`subsec_mdl-condition-number` 在方程组

$$
x_1+x_2=2, \qquad x_1+1.0001\,x_2=2.0001 ,
$$

上展示了这种答案可以多么脆弱。解是 $(1,1)$，把第二个右端项抬高 $10^{-4}$——数据
的相对变化仅 $3.5\times10^{-5}$——就会把它移到 $(0,2)$。每个方程是平面上的一条
直线，解就是两线相交之处。这两条直线的斜率为 $-1$ 与 $-0.9999$，以 $0.003^\circ$
的夹角相交，因此稍微平移其中一条，交点就会沿另一条滑出很远
（:numref:`fig_mdl-opt-two-lines`）。

![当线性方程组的直线近乎平行时，它对扰动敏感。(a) 两条垂直的直线相交于 $(1,1)$；把第二条平移 $0.1$，交点移动 5%：放大因子 $1$，$\kappa=1$。(b) 直线 $x_1+x_2=2$ 与 $x_1+1.1x_2=2.1$ 也相交于 $(1,1)$，但同样的平移把交点移到 $(0,2)$，$\mathbf{b}$ 变化 3.4% 导致 100% 的变化：放大因子 $29$，受 $\kappa\approx42$ 约束。正文中的方程组以 $1.0001$ 代替 $1.1$，在 $0.003^\circ$ 夹角与 $\kappa\approx4\times10^4$ 下有相同的几何。](../img/mdl-opt-two-lines.svg)
:label:`fig_mdl-opt-two-lines`

让我们换个方向读同样的数字。假设一个求解器对原方程组返回了
$\hat{\mathbf x}=(0,2)$。它的**前向误差**——到真实解的距离——是 100%。然而
$(0,2)$ 是一个邻近问题的精确解，即 $b_2$ 改变了 $10^{-4}$ 的那个。这种数据改变的最
小值就是**后向误差**。一个后向误差很小的求解器精确地解出了一个邻近的问题，但它
仍可能离答案很远。

差多远是问题而非求解器的性质。它又是
:numref:`subsec_mdl-relative-condition-number` 的条件数，此时是针对函数
$\mathbf b\mapsto\mathbf A^{-1}\mathbf b$：输入的相对变化能变成输出的相对变化的最
大因子，对所有右端项和所有变化方向取最大。对一个奇异值为
$\sigma_1\ge\cdots\ge\sigma_d>0$ 的矩阵，该因子是 $\kappa(\mathbf A)=\sigma_1/\sigma_d$
（:numref:`subsec_mdl-condition-number`），对这两条直线约为 $4\times10^4$。平移
$(0,10^{-4})$ 实现了其中 $2.8\times10^4$，因为它并未沿着被放大得最厉害的方向。

### 后向误差与前向误差

对线性方程组 $\mathbf A\mathbf x=\mathbf b$ 与计算出的解 $\hat{\mathbf x}$，前向
误差是 $\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$，后向误差是使 $\hat{\mathbf x}$
成为精确解的数据改变的最小尺寸。若一个算法的后向误差在 $u$ 的量级上，则称它是
**后向稳定的**（backward stable），即它返回的是与给定问题相差约一次数据舍入的问题
的精确答案。SVD 与 QR 分解是后向稳定的，`np.linalg.solve` 所用的带主元的 LU 分解
在实践中也是。单趟方差则不是：任何数据集的方差都非负，因此负的输出不是任何数据的
精确方差。

该定义要求对所有数据改变做最小化。幸运的是，对矩阵的改变它有闭式解，可由残差算出。

**命题（由残差给出后向误差）。** *设 $\hat{\mathbf x}\ne\mathbf 0$ 且
$\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$。使
$(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ 的最小
$\|\Delta\mathbf A\|_2$ 为 $\|\mathbf r\|/\|\hat{\mathbf x}\|$，由
$\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ 取得。*

**证明。** 任何这样的 $\Delta\mathbf A$ 满足
$\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$，
因此 $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$。秩一矩阵
$\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ 把 $\hat{\mathbf x}$ 映到
$\mathbf r$，其范数为
$\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$。
$\blacksquare$

相对于 $\mathbf A$ 的尺寸，后向误差是

$$
\omega=\frac{\|\mathbf b-\mathbf A\hat{\mathbf x}\|}{\|\mathbf A\|\,\|\hat{\mathbf x}\|} .
$$
:eqlabel:`eq_mdl-opt-residual-backward-error`

小的残差证明小的后向误差，无论问题的条件如何。对双线方程组中的
$\hat{\mathbf x}=(0,2)$，$\mathbf r=(0,-10^{-4})$，
$\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$。同时扰动 $\mathbf b$ 的版本归功
于 Rigal 与 Gaches（见 :citet:`Higham.2002`）。浮点下残差本身也是带着舍入误差计算
的，因此打印出的低于约 $u$ 的 $\omega$ 值是噪声。

条件数把后向误差转换成前向误差。这是要记住的结果，其证明只需要两个范数
$\|\mathbf A\|=\sigma_1$ 与 $\|\mathbf A^{-1}\|=1/\sigma_d$
（:numref:`sec_mdl-svd-low-rank`）。

**命题（前向误差 $\le$ 条件数 $\times$ 后向误差）。** *设 $\mathbf{A}$ 可逆，
$\mathbf{A}\mathbf{x} = \mathbf{b}$，并设计算出的 $\hat{\mathbf{x}}$ �确解邻近
系统 $(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$，其中
$\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$。则*

$$
\frac{\|\hat{\mathbf{x}} - \mathbf{x}\|}{\|\hat{\mathbf{x}}\|}
\;\le\; \kappa(\mathbf{A})\, \omega .
$$
:eqlabel:`eq_mdl-opt-backward-forward`

**证明。** 从 $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ 中减去
$\mathbf{A}\mathbf{x} = \mathbf{b}$ 得
$\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$，
于是 $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$，且

$$
\|\hat{\mathbf{x}} - \mathbf{x}\|
\le \|\mathbf{A}^{-1}\|\, \|\Delta\mathbf{A}\|\, \|\hat{\mathbf{x}}\|
\le \frac{1}{\sigma_d}\, \sigma_1\, \omega\, \|\hat{\mathbf{x}}\|
= \kappa(\mathbf{A})\,\omega\, \|\hat{\mathbf{x}}\| .
\qquad\blacksquare
$$

这里的误差是相对于 $\hat{\mathbf x}$，即我们手上的向量度量的。相对于真值
$\mathbf x$，代入 $\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$
并对 $\|\hat{\mathbf x}-\mathbf x\|$ 求解，当 $\kappa\omega<1$ 时得到界
$\kappa\omega/(1-\kappa\omega)$，一阶近似下相同。在双线方程组上，
$\kappa\omega=4\times10^4\cdot
2.5\times10^{-5}=1.0$，相对于 $\hat{\mathbf x}$ 的误差为
$\|(-1,1)\|/\|(0,2)\|=0.71$，落在界内。对右端项而非矩阵中的误差，相应的界见
:numref:`subsec_mdl-condition-number`。

后向稳定的求解器有 $\omega\approx u$，对界取 $\log_{10}$ 就得到经验法则

$$
\textrm{correct digits in } \hat{\mathbf{x}}
\;\approx\; \textrm{digits carried by the format} \;-\; \log_{10} \kappa(\mathbf{A}).
$$

该法则是最坏情形。$\kappa=10^3$ 的矩阵可能损失 fp32 七位数字中的三位。本章的贯穿
例子 $\tfrac12(x_1^2+1000x_2^2)$ 恰有那个 $\kappa$ 却一位不损：它的矩阵是对角的，
每个未知量只做一次正确舍入的除法。

### 例子：希尔伯特矩阵

**希尔伯特矩阵** $\mathbf H_{ij}=1/(i+j-1)$（$i,j=1,\ldots,n$）的条件数随 $n$ 指数
增长：它的行以上述两条直线同样的方式变得近乎平行。我们求解
$\mathbf H\mathbf x=\mathbf b$，其中 $\mathbf b=\mathbf H\mathbf 1$ 的精确解为
$\mathbf 1$，并把前向误差与经验法则及后向误差
:eqref:`eq_mdl-opt-residual-backward-error` 比较。在评判求解器之前有一个疑点要先
说明。在 fp64 中计算 $\mathbf b=\mathbf H\mathbf 1$ 会对 $\mathbf b$ 的每个元素
舍入，这是求解器开始之前就有的相对尺寸 $u$ 的数据改变。（对元素 $1/3$、$1/7$……
的舍入在此无害，因为 $\mathbf b$ 是由已存储的矩阵构造的。）单凭这一点代价多大？
每个 fp64 数都是有理数，因此存储的方程组也可以不做任何舍入而求解——对 `Fraction`
元素做 Gauss–Jordan 消元即可。下表在 `np.linalg.solve` 的误差旁边报告了这一精确
求解的误差。

```{.python .input #mdl-numerical-stability-conditioning-example-the-hilbert-matrix-1}
def solve_exact(A, b):
    """Gauss-Jordan elimination in exact rational arithmetic."""
    M = [[Fraction(a) for a in row] + [Fraction(c)] for row, c in zip(A, b)]
    n = len(M)
    for j in range(n):              # no pivoting: A is positive definite here
        for i in range(n):
            if i != j:
                r = M[i][j] / M[j][j]
                M[i] = [a - r * c for a, c in zip(M[i], M[j])]
    return np.array([float(M[i][n] / M[i][i]) for i in range(n)])
```

对维数 $n \in \{4, 6, 8, 10, 12\}$，我们构造 $n \times n$ 希尔伯特矩阵 `H` 与右端项
`b = H @ x_true`，跨条件数、前向误差、保留位数与后向误差比较浮点求解器
`np.linalg.solve(H, b)` 与 `solve_exact(H, b)`：

```{.python .input #numerical-stability-conditioning-hilbert}
print(' n     kappa  forward error  digits kept  16 - log10 kappa  backward error'
      '  exact solve error')
for n in [4, 6, 8, 10, 12]:
    i = np.arange(n)
    H = 1.0 / (1.0 + i[:, None] + i[None, :])   # Hilbert matrix
    x_true = np.ones(n)
    b = H @ x_true
    x_hat = np.linalg.solve(H, b)
    kappa = np.linalg.cond(H)
    fwd = np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true)
    omega = (np.linalg.norm(b - H @ x_hat)
             / (np.linalg.norm(H, 2) * np.linalg.norm(x_hat)))
    exact = np.linalg.norm(solve_exact(H, b) - x_true) / np.linalg.norm(x_true)
    print(f'{n:2d}  {kappa:8.1e}  {fwd:13.1e}  {-np.log10(fwd):11.1f}'
          f'  {16 - np.log10(kappa):16.1f}  {omega:14.1e}  {exact:17.1e}')
```

保留位数从 $n=4$ 时的约 $13$ 位跌到 $n=12$ 时的不足一位，而后向误差保持在约
$10^{-16}$ 或以下：每个计算出的向量都精确求解了一个在存储值的第十六或十七位上与
其有所不同的方程组。那么，丢失的位数该归罪于求解器吗？最后一列为它开脱。对存储
系统的精确求解完全不犯任何舍入误差，却在每一行都错开同量级——$n=8$、$10$ 与
$12$ 时分别约为 $10^{-7}$、$10^{-4}$ 与 $10^{-1}$。位数是在 $\mathbf b$ 被存储时、
任何求解器运行之前就丢掉的。经验法则悲观了约一位（从约半位到约一位半，随行而异），
因为误差并未沿被放大最厉害的方向排列。在 $n=12$ 时，$\kappa u\approx2$，界不再
约束任何东西。最后几位小数随 LAPACK 构建而变；趋势则不会。

### 正规方程的条件数

满列秩的 $\mathbf A\in\mathbb R^{n\times d}$ 上的最小二乘问题
$\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$ 由正规方程
$\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$ 求解。这是一条
代数等价却经过条件更差的矩阵的路线（:numref:`subsec_mdl-condition-number`）：

$$
\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2 .
$$
:eqlabel:`eq_mdl-opt-kappa-squared`

我们以前见过它，就在单趟方差里：方便的公式把问题的条件数平方了。按经验法则，正规
方程可能损失约 $2\log_{10}\kappa$ 位数字。用 QR（$\mathbf A=\mathbf Q\mathbf R$，
$\mathbf Q$ 正交且 $\mathbf R$ 三角）或 SVD 的求解直接作用于 $\mathbf A$，损失约
$\log_{10}\kappa$，*当残差 $\mathbf b-\mathbf A\mathbf w$ 很小时*。残差大时，最小
二乘问题本身更敏感：其条件数约为 $\kappa+\kappa^2\tan\theta$，其中 $\theta$ 是
$\mathbf b$ 与 $\mathbf A$ 的列空间之间的夹角。此时 QR 与 SVD 也损失接近
$2\log_{10}\kappa$ 位，但绝不多于问题所强制的；正规方程则无论残差大小都损失那么多。

本章的贯穿例子条件太好，显示不出差别：其设计有
$\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$，故 $\kappa(\mathbf A)=\sqrt{1000}\approx32$。
因此该单元用随机正交因子和落在列空间内的右端项（零残差）构造更难的设计，
$\kappa(\mathbf A)=10^3$ 与 $10^6$。我们预期 3 位和 6 位的差距：

```{.python .input #numerical-stability-conditioning-normal-equations}
rng = np.random.default_rng()
n, d = 100, 10
for kappa in [1e3, 1e6]:
    U, _ = np.linalg.qr(rng.normal(size=(n, d)))    # orthonormal columns
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    sigma = np.logspace(0, -np.log10(kappa), d)     # kappa(A) as chosen
    A = U * sigma @ V.T                             # A = U diag(sigma) V^T
    w_true = rng.normal(size=d)
    b = A @ w_true                                  # zero residual
    w_ne = np.linalg.solve(A.T @ A, A.T @ b)        # normal equations
    w_ls = np.linalg.lstsq(A, b, rcond=None)[0]     # SVD-based solve
    digits = [-np.log10(np.linalg.norm(w - w_true) / np.linalg.norm(w_true))
              for w in (w_ne, w_ls)]
    print(f'kappa(A) = {kappa:.0e}: normal equations keep {digits[0]:4.1f} '
          f'digits, lstsq keeps {digits[1]:4.1f}')
```

在 $\kappa(\mathbf A)=10^3$ 时，正规方程保留约 $10$ 到 $12$ 位，而 `lstsq` 约
$14$ 位；在 $10^6$ 时，约 $4$ 到 $6$ 位对约 $11$ 到 $13$ 位。确切位数每次运行会
浮动一两位；差距散布在 $\log_{10}\kappa$ 附近，大多与它相差不到一位。这就是
`lstsq` 与 :numref:`subsec_mdl-pseudoinverse` 的伪逆从 SVD 而非
$(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$ 出发的原因。

### 岭正则化与条件数

当 $\kappa(\mathbf A)$ 本身很大时——因为特征近乎共线或设计矩阵秩亏——任何算法选择
都无济于事：问题必须改变。有一种改变能保住答案。**预条件子**（preconditioner）
通过更换变量使新问题条件更好，且其解可映射回原问题的解。把 $\mathbf A$ 的每一列
除以其范数就是一个例子（练习
:exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`），而
:numref:`sec_mdl-adaptive-stochastic-methods` 的逐坐标步长则在优化器内部做着同样
的事。

岭正则化则改变答案。它最小化
$\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$，
其最小化子为

$$
\mathbf{w}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda \mathbf{I})^{-1} \mathbf{A}^\top \mathbf{b} ,
$$
:eqlabel:`eq_mdl-opt-ridge-solution`

即 :numref:`subsec_mdl-pseudoinverse` 的岭解。设 $\sigma_1\ge\cdots\ge\sigma_d\ge0$
为 $\mathbf A\in\mathbb R^{n\times d}$ 的奇异值，秩之外取 $\sigma_i=0$。矩阵
$\mathbf A^\top\mathbf A+\lambda\mathbf I$ 具有 $\mathbf A^\top\mathbf A$ 的特征
向量与特征值 $\sigma_i^2+\lambda\ge\lambda>0$。因此它是正定的，即使 $\mathbf A$
秩亏也可逆，且

$$
\kappa(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})
= \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda} .
$$
:eqlabel:`eq_mdl-opt-ridge-kappa`

只要 $\sigma_1>\sigma_d$，这个比值就随 $\lambda$ 严格递减（其导数为
$(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$），并在 $\lambda\to\infty$ 时
趋于 $1$。加上 $\lambda$ 抬高了谱的下限。当 $\lambda\ll\sigma_1^2$ 时它几乎不动
上限，因此一旦 $\lambda\gg\sigma_d^2$，$\kappa$ 大约按 $1/\lambda$ 的比例下降。
二阶优化器的阻尼项与高斯过程回归中加到核矩阵上的抖动（:numref:`chap_gp`）都是这个
$\lambda\mathbf I$ 的别名。

代价是另一个最小化子。在当下的记号下，设 $\mathbf v_i$ 为 $\mathbf A$ 的右奇异
向量，$\mathbf w_0=\mathbf A^+\mathbf b$ 为最小范数最小二乘解，
:numref:`subsec_mdl-pseudoinverse` 的滤波因子为

$$
\mathbf w_\lambda=\sum_{i=1}^d\frac{\sigma_i^2}{\sigma_i^2+\lambda}\,(\mathbf v_i^\top\mathbf w_0)\,\mathbf v_i .
$$
:eqlabel:`eq_mdl-opt-filter-factors`

岭正则化对 $\sigma_i$ 小的方向抑制得最厉害，而未正则化的求解恰恰在这些方向上以
$1/\sigma_i$ 放大数据误差。:numref:`fig_mdl-opt-conditioning-ellipse` 展示了对水平
集的影响；每个面板都以其自身的最小化子为中心，因此最小化子向原点的移动并未画出。

![加入岭项 $\tfrac\lambda2\|\mathbf{w}\|^2$ 前后最小二乘目标的水平集，为使两个面板都清晰可读而取 $\kappa=16$（贯穿例子的 $\kappa=1000$ 会画成一条线）。惩罚把 $\mathbf{A}^\top\mathbf{A}$ 的每个特征值抬高 $\lambda$；半轴与 $1/\sqrt{\sigma_i^2+\lambda}$ 成正比，在曲率小的地方长，谷地随之圆化为碗形。橙色：从同一起点出发、取各面板最优固定步长的梯度下降迭代；绿色箭头：主轴，按其曲率标注。](../img/mdl-opt-conditioning-ellipse.svg)
:label:`fig_mdl-opt-conditioning-ellipse`

同一个 $\kappa$ 也支配着岭目标上梯度下降的步数。在最优固定步长下，条件数为
$\kappa>1$ 的二次型上的梯度下降每步以 $\rho=(\kappa-1)/(\kappa+1)$ 收缩误差
（:numref:`sec_mdl-gradient-based-optimization`）。从原点出发时误差为
$-\mathbf w^\star$，$k$ 步后相对误差为
$\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$，因此容差
$0<\mathrm{tol}<1$ 在

$$
k \le \left\lceil\frac{\log(1/\mathrm{tol})}{\log\frac{\kappa+1}{\kappa-1}}\right\rceil
\le \left\lceil\frac\kappa2\,\log\frac1{\mathrm{tol}}\right\rceil
\quad\textrm{steps.}
$$
:eqlabel:`eq_mdl-opt-gd-iteration-bound`

之内达到。第二个不等式成立是因为
$\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$。对六位数字，
它允许每个单位的 $\kappa$ 花费 $\tfrac12\log10^6=6.9$ 步；在多于两维中运行可能更早
结束（练习
:exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`）。

给定的 $\lambda$ 能省多少步，又付出什么代价？我们在贯穿例子上度量两者。其目标
$\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ 就是最小二乘，其中
$\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$、$\mathbf A^\top\mathbf b=(1,1000)$。
它的最小化子是 $(1,1)$，因此岭最小化子直接展示了两个滤波因子。函数 `gd_iterations`
以最优固定步长运行梯度下降并返回步数与岭最小化子：

```{.python .input #numerical-stability-conditioning-ridge}
def gd_iterations(AtA, Atb, lam, tol=1e-6):
    """GD steps at step 2/(L+mu) to reach relative error tol on ridge."""
    M = AtA + lam * np.eye(len(Atb))
    w_star = np.linalg.solve(M, Atb)
    mu, L = np.linalg.eigvalsh(M)[[0, -1]]
    eta, w, k = 2 / (L + mu), np.zeros(len(Atb)), 0
    while np.linalg.norm(w - w_star) > tol * np.linalg.norm(w_star):
        w, k = w - eta * (M @ w - Atb), k + 1
    return k, w_star

AtA, Atb = np.diag([1.0, 1000.0]), np.array([1.0, 1000.0])
print('lambda   kappa  steps  steps/kappa  ridge minimizer')
for lam in [0, 1, 10, 100, 1000]:
    kappa = (1000 + lam) / (1 + lam)
    k, w_star = gd_iterations(AtA, Atb, lam)
    print(f'{lam:6d} {kappa:7.1f} {k:6d} {k / kappa:12.2f}  {w_star.round(4)}')
```

条件数从 $1000$ 降到 $2$，随 $\lambda$ 从 $0$ 到 $1000$；步数随之从 $6{,}908$ 降到
$13$。步数与 $\kappa$ 之比保持在 $6.9$ 附近（$\kappa$ 小时近似 $2/\kappa$ 较松，
而且向上取整到整步也有影响）。最后一列显示省下的步数付出了什么。在 $\lambda=1$
时，慢方向（$\sigma^2=1$）被减半到 $0.5$，而刚性方向（$\sigma^2=1000$）只移动
$0.1\%$。在 $\lambda=1000$ 时刚性方向也被减半。对 $\lambda$ 的扫描把 $\kappa$ 与
步数放在一起展示：

```{.python .input #mdl-numerical-stability-conditioning-ridge-regularization-and-conditioning-1}
lams = np.logspace(-2, 3, 11)
kappas = (1000 + lams) / (1 + lams)
steps = [gd_iterations(AtA, Atb, lam)[0] for lam in lams]
d2l.plot(lams, [kappas, steps], 'lambda', None,
         legend=['kappa', 'GD steps to 1e-6'], xscale='log', yscale='log')
```

在双对数坐标下两条曲线平行，相隔因子 $6.9$，且当 $\lambda$ 落在特征值 $1$ 与
$1000$ 之间时斜率接近 $-1$。岭正则化同时改善线性求解与梯度下降的条件，其代价是
通过收缩解来支付。:numref:`subsec_mdl-weight-decay-duality` 证明惩罚
$\tfrac\lambda2\|\mathbf w\|^2$ 对应于对 $\|\mathbf w\|$ 的约束，因此出于统计原因
选择的 $\lambda$ 同时设定了计算的条件。

这些工具没有一个覆盖随迭代多步增长的误差，例如穿过一百层的梯度；
:numref:`sec_numerical_stability` 将处理它。

## 小结

浮点格式以约 $p$ 位相对精度和有限的指数范围存储数字。每次舍入引入至多
$u=2^{-p-1}$ 的相对误差，而上溢、下溢与丢失的小更新是相对模型不显示的绝对效应。
softmax 与交叉熵失败，是因为它们经过格式装不下的值；单趟方差失败，是因为它对几乎
相等的大数做减法；它们的答案没有一个极端。最大平移、从 logits 计算的交叉熵与
Welford 递推绕开了弯路。相对条件数 $\kappa_f=|xf'/f|$ 把坏算法与难问题区分开来：
当它很小而算出的答案很差时，罪在算法。对线性方程组，$\kappa(\mathbf A)$ 用 $\kappa$
乘以后向误差来界定前向误差，而残差证明后向误差，因此约损失 $\log_{10}\kappa$ 位
数字，经正规方程则加倍。岭正则化给每个奇异值的平方加上 $\lambda$，同时降低求解与
梯度下降的 $\kappa$，代价是按滤波因子 $\sigma_i^2/(\sigma_i^2+\lambda)$ 收缩解。

## 习题

1. **损失缩放窗口。** 损失缩放把损失乘以因子 $S$，从而把每个梯度乘以 $S$，并在
   梯度被转换为 fp32 之后把它们除以 $S$。在 fp16 中，最小正规数是
   $2^{-14} \approx 6.1 \times 10^{-5}$，最小次正规数是
   $2^{-24} \approx 6.0 \times 10^{-8}$（低于 $2^{-25}$ 的值舍入为零），最大有限数
   是 $65504$。设某个网络的精确非零梯度元素的量级在 $10^{-9}$ 与 $10^{-1}$ 之间，
   且反向传播以 fp16 计算缩放后的梯度。
    1. 找出所有使每个缩放后的梯度都是 fp16 正规数的 2 的幂 $S$。
    1. 一个更深的网络的梯度量级在 $10^{-12}$ 与 $10^{-1}$ 之间。证明没有缩放能把
       它们全部保持为正规。取避免上溢的最大 2 的幂 $S$。量级 $10^{-12}$ 的缩放
       梯度还剩几个有效比特，其相对舍入误差是多少？
    1. 动态损失缩放（:numref:`subsec_loss_scaling`）选取避免上溢的最大缩放，从而
       牺牲最小的梯度。为什么牺牲它们是更好的选择？
    1. 当梯度以 bf16 计算时，前两个子题的答案如何变化？
   :exlabel:`ex_mdl-numerical-stability-conditioning-loss-scale-window`

1. [code] **怪问题还是怪算法。** 下面的每个表达式都在 fp32 中求值。对每一个，计算
   在所述情形下*函数*的相对条件数 :eqref:`eq_mdl-opt-kappa-f`，以及*按原样写出的
   公式*的抵消因子 :eqref:`eq_mdl-opt-cancellation-factor`。判断该归罪于问题还是
   算法，并改写公式使其误差与问题的误差相当。两种形式都与 fp64 对照检验。
    1. $ax^2 + bx + c = 0$（$b > 0$ 且 $b^2 \gg 4|ac|$）中量级较小的根，视为 $c$
       的函数，例如 $a = c = 1$、$b = 10^4$。（提示：乘以共轭。）
    1. 函数 $\log(1 - e^{-x})$（$x > 0$），它从 $\log q = -x$ 计算 $\log(1 - q)$，
       在 $x \in \{10^{-6}, 10^{-3}, 1, 20\}$ 处。找出一个对小 $x$ 准确的表述和
       一个对大 $x$ 准确的表述，并选择一个切换点。
    1. logit $t$ 与标签 $1$ 的二元交叉熵 $\log(1+e^{-t})$，在
       $t\in\{-800,-50,0,50\}$ 处。原样写出的公式在哪些点上上溢，在哪些点上返回
       $0$？证明 $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ 等于它、从不上溢且不损失
       位数。它是 log-sum-exp 三明治的哪一部分？
    1. $\sqrt{x+1}-\sqrt x$ 在 $x=10^8$ 处。
   :exlabel:`ex_mdl-numerical-stability-conditioning-blame`

    *第 2 部分改编自 Martin Mächler, [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf), Section 2。*

1. [code] **浮点下的正规方程。** 正规方程把条件数平方
   :eqref:`eq_mdl-opt-kappa-squared`。
    1. 对 $\tau > 0$，:citet:`Lauchli.1961` 的 $(m + 1) \times m$ 矩阵
       $\mathbf{A}$ 的第一行全为 1，其下为 $\tau\mathbf{I}$。计算
       $\mathbf{A}^\top\mathbf{A}$、$\mathbf{A}$ 的奇异值与 $\kappa(\mathbf{A})$。
       证明当 $\tau = 10^{-8}$ 时，$\mathbf{A}^\top\mathbf{A}$ 在 fp64 中舍入为
       奇异矩阵。当 $\mathbf b$ 落在 $\mathbf A$ 的值域中时，
       :numref:`subsec_mdl-conditioning-revisited` 的经验法则为基于 QR 的最小二乘
       求解预言多少位准确数字？残差大时预测有何变化？
    1. 修改 `#numerical-stability-conditioning-normal-equations` 单元，对
       $k = 2, \ldots, 10$ 扫描 $\kappa(\mathbf{A}) = 10^k$。把正规方程与 `lstsq`
       的准确位数对 $k$ 画出，并加上两条经验法则线 $16-2k$ 与 $16-k$。法则在哪个
       $k$ 预言正规方程不保留任何准确数字，你在那里观察到什么？

1. [code] **作为预条件的特征缩放。** 以不同单位度量的特征使设计矩阵各列的范数
   相差悬殊。设 $\mathbf{X}$ 是元素服从标准正态的 $200 \times 5$ 矩阵，
   $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$，
   $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$，其中 $\mathbf{w}^\star$ 随机。
    1. 把 `#numerical-stability-conditioning-ridge` 单元中接受 $\mathbf A^\top\mathbf A$
       与 $\mathbf A^\top\mathbf b$ 的 `gd_iterations` 应用于该设计（$\lambda = 0$）。
       计算 $\kappa(\mathbf{A}^\top\mathbf{A})$，把步数与界
       :eqref:`eq_mdl-opt-gd-iteration-bound` 比较。通过起点的误差在
       $\mathbf A^\top\mathbf A$ 两个极端特征向量上的分量解释缺口。
    1. 把 $\mathbf{A}$ 的每一列除以其范数并重复测量。重缩放问题的最小化子如何映射
       回 $\mathbf{w}^\star$？
    1. :numref:`sec_mdl-curvature-methods` 的练习
       :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` 的第 2 部分
       在新坐标 $\mathbf{u}$（$\mathbf{w} = \mathbf T\mathbf{u}$）下把梯度下降写成
      由正定矩阵 $\mathbf P$ 预条件的原问题的梯度下降，更新为
       $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$。
       哪个 $\mathbf T$ 与哪个 $\mathbf P$ 对应于列缩放？$\mathbf P$ 与
       $\mathbf{A}^\top\mathbf{A}$ 的对角有何关系？
   :exlabel:`ex_mdl-numerical-stability-conditioning-feature-scaling`

1. [code] **随机舍入。** ● 随机舍入
   :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` 把实数 $x$ 以概率
   $q = (x - x_-)/(x_+ - x_-)$ 舍入到相邻可表示值中的 $x_+$（$x_- < x_+$），
   否则舍入到 $x_-$。
    1. 证明舍入值的期望为 $x$、方差为 $q(1 - q)\Delta^2 \le \Delta^2/4$，其中
       $\Delta = x_+ - x_-$。
    1. 一个 bf16 权重从 $w = 1$ 出发，接收 $K = 1000$ 个 $-10^{-4}$ 的更新，每次
       更新后做随机舍入。权重保持在 $[0.5, 1]$ 内，那里 bf16 的间距为
       $\Delta = 2^{-8}$。证明不同步的舍入误差不相关，并预测最终权重的均值与
       标准差。舍入到最近会产生哪个最终权重？
    1. 对正的 fp32 数，在其比特模式上加一个取自 $\{0, \ldots, 2^{16} - 1\}$ 的
       均匀随机整数，然后清掉低 16 位，就把它随机舍入到 bf16。解释原因。在
       :numref:`subsec_mdl-floating-point` 的 `to_bf16` 函数旁实现这种舍入，并用
       1000 次独立运行检验上一子题的预测。与接收相同更新的 fp32 主权重副本比较。
   :exlabel:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`

1. **精确的减法。** ● 减法可以是精确的，却仍返回不准确的结果。
    1. 证明界 :eqref:`eq_mdl-opt-cancellation-factor` 对满足
       $|\delta_a|,|\delta_b|\le u$ 的适当 $\delta_a$、$\delta_b$ 可以取到。
    1. 证明 Sterbenz 引理 :cite:`Sterbenz.1974`：若 $a$ 与 $b$ 是格式
       :eqref:`eq_mdl-opt-float-format` 中满足 $b/2 \le a \le 2b$ 的浮点数，则
       $a - b$ 是浮点数，因此计算出的差是精确的。假设格式包含次正规数。
    1. 在 `#numerical-stability-conditioning-log1p` 单元中，fp32 差 $a - b$ 与真值
       $3.0 \times 10^{-7}$ 相差约 20%。用 Sterbenz 引理与打印的 ulp 数验证减法是
       精确的，计算存储的 $a$ 与 $b$ 的相对误差，并检查第一子题的界覆盖该误差。
   :exlabel:`ex_mdl-numerical-stability-conditioning-exact-subtraction`

1. [code] **合并运行矩。** ● 数据并行训练在分片上计算统计量再合并它们。设分片 $A$
   持有 $k_A$ 个值，均值 $m_A$、居中平方和 $M_A$；分片 $B$ 持有 $k_B$ 个值，
   $m_B$ 与 $M_B$。
    1. 用 $k_A$、$m_A$、$M_A$、$k_B$、$m_B$、$M_B$ 推导两分片并集的均值 $m$ 与
       居中平方和 $M$ 的精确公式。
    1. 证明 $k_B = 1$ 的情形就是 Welford 递推 :eqref:`eq_mdl-opt-welford`。
    1. 把 `#numerical-stability-conditioning-welford` 单元的 $10^5$ 个样本用
       `np.array_split` 分成大小近乎相等的 $2^j$ 个分片，$j \in \{1, 4, 8\}$。用
       Welford 递推计算每个分片的统计量，按二叉树成对合并，并把方差与两趟参照
       比较。第二次合并分片时改为把它们的和 $\sum_i x_i$ 与 $\sum_i x_i^2$ 相加
       并应用单趟公式。解释差别。
   :exlabel:`ex_mdl-numerical-stability-conditioning-pairwise-merge`

1. [code] **求和误差增长。** ● 设 $S_n = \sum_{i=1}^n x_i$，$\hat S_n$ 为其计算
   值。按顺序求和的最坏情形界为
   $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$。
    1. 对 $n = 2^k$，递归成对求和把项分成两半，递归地对每一半求和，再把两个结果
       相加。证明它满足
       $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$。
    1. 对存储为 fp32 的 $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ 个 $[0, 1)$
       上的均匀随机数，以 float64 为参照测量按顺序求和（`np.cumsum(x)[-1]`）、
       `np.sum`（分块的成对求和）与 Kahan 补偿求和 :cite:`Kahan.1965` 的相对误差。
       Kahan 方法维护一个更正量 $c$：每次加法 $t = s + y$ 后置 $c = (t - s) - y$，
       并从下一项中减去 $c$。把三个误差对 $n$ 画出，并加上两个界。
    1. 与最坏情形界相比，按顺序求和的实测误差随 $n$ �长得有多快，为什么？为什么
       正文中 $10^7$ 个 $0.1$ 的求和如此接近最坏情形？
    1. 在大 $n$ 时，限制两个准确方法误差的是什么？
   :exlabel:`ex_mdl-numerical-stability-conditioning-summation-error-growth`

    *改编自 Steven G. Johnson, [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf), Problem 4。*

1. [code] **混合精度迭代细化。** ●● 混合精度训练把大部分算术放在低精度中，而把
   累积小更正的量放在高精度中。迭代细化 :cite:`Moler.1967,Carson.Higham.2018`
   对 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 应用同样的分工：$O(n^3)$ 的分解在低精度
   中运行，只有 $O(n^2)$ 的残差工作在高精度中运行。从 fp32 解 $\mathbf{x}_0$
   出发，反复计算
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   其中残差与更新在 fp64 中计算，更正 $\mathbf{d}_k$ 来自一次 fp32 求解。
    1. 把 fp32 求解建模为后向稳定的，
       $\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$，其中
       $u_{32} = 2^{-24}$、$c$ 为中等常数，并忽略 fp64 的舍入误差。证明误差
       $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ 满足
       $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$。用 $c\,\kappa(\mathbf{A})\,u_{32}$ 的项
       推导一个收缩因子，并说明它何时小于 $1$。
    1. 对 `#numerical-stability-conditioning-hilbert` 单元的希尔伯特矩阵
       （$n = 3, \ldots, 10$）实现该迭代，对 $\mathbf{H}$ 与 $\mathbf{r}_k$ 的 fp32
       副本使用 `np.linalg.solve` 求更正。记录十次迭代中的前向误差，并把其终值与
       fp64 求解的结果比较。对哪些 $n$ 细化达到了 fp64 求解的精度？对哪些 $n$ 它
       仍收敛，但慢得无法在十次迭代内达到该精度？对哪些 $n$ 误差增长？
    1. 对每个 $n$ 估计实测的每次迭代收缩率，并与 $\kappa(\mathbf{H})\,u_{32}$ 以及
       $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$ 的谱半径比较，其中
       $\hat{\mathbf{H}}$ 是 $\mathbf{H}$ 的 fp32 副本、逆在 fp64 中施加。本实验
       中哪个扰动主导了 $\Delta\mathbf{A}_k$，第一子题的界有多悲观？

[Discussions](https://d2l.discourse.group/t/36832)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.8]{.kicker}

数值稳定性与条件数<br>**IEEE 浮点 · 最大平移 softmax · 灾难性抵消 · Welford 方差 · 矩阵条件数与岭正则化**
:::
:::

::: {.slide title="数值失败的两种面目：NaN 与无声漂移"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **简单问题上的不稳定算法：** 对 $\mathbf{z} = (1000, 1001, 1002)$ 的朴素 softmax 上溢 $e^{1000} = \infty \implies \text{NaN}$，最大平移改写 $\mathbf{z} - \max(\mathbf{z})$ 可完全治愈。
- **病态问题上的稳定求解器：** 在 $12 \times 12$ 希尔伯特系统（$\kappa \approx 1.7 \times 10^{16}$）上，`np.linalg.solve` 的后向误差 $\omega \approx 10^{-16}$，却返回偏差 30% 的答案——需要对问题正则化。
:::

::: {.col .fig .big}
@fig:ch35-opt-nan-vs-silent-drift
:::
:::
:::

::: {.slide title="二进制浮点网格与相对间距"}
[Floating-Point Arithmetic]{.kicker}

::: {.cols .vc}
::: {.col}
正规浮点数是二进制科学记数法：二进制小数点后有 $p$ 个尾数（significand）比特，以及一个整数指数 $e$：

$$x = (-1)^s \cdot (1.b_1 b_2 \ldots b_p)_2 \cdot 2^e$$

- **恒定的相对间距：** 每个倍程 $[2^e, 2^{e+1})$ 恰容纳 $2^p$ 个等距网格点，相邻两点相距 $2^{e-p}$。
- **机器 epsilon 与单位舍入：** $1$ 上方的间隔是 $\varepsilon_{\mathrm{mach}} = 2^{-p}$。把任何实数 $x$ 舍入到最近网格点至多移动半间距，故 $\mathrm{fl}(x) = x(1 + \delta)$，相对误差受单位舍入 $u$ 约束：
  $$|\delta| \le u = \tfrac12\varepsilon_{\mathrm{mach}} = 2^{-p-1}$$
:::

::: {.col .fig}
@fig:mdl-opt-fp-number-line
:::
:::
:::

::: {.slide title="深度学习的格式：动态范围对精度"}
[Floating-Point Arithmetic]{.kicker}

现代深度学习在比 `fp64`（$p = 52$，$u \approx 1.1 \times 10^{-16}$）更窄的五种格式之间权衡尾数精度（$p$）与指数动态范围：

@!numerical-stability-conditioning-finfo

- **`fp16` 对 `bfloat16`：** `fp16` 保留 $p = 10$ 个尾数比特（约 3 位十进制数字）但只有 $5$ 个指数比特，在 $65{,}504$ 处上溢。`bfloat16` 保留 `fp32` 的全部 $8$ 个指数比特（可达 $3.4 \times 10^{38}$），而把尾数截断到 $p = 7$ 比特（$\varepsilon_{\mathrm{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$，$u = 2^{-8} \approx 3.9 \times 10^{-3}$）。
:::

::: {.slide title="舍入到最近、平局取偶与上溢上限"}
[Floating-Point Arithmetic]{.kicker}

因为 `bfloat16` 就是一个 `fp32` 字的最高 16 位，把 `fp32` 转换为 `bfloat16` 即舍掉低 16 位，并对精确中点平局（`0x8000`）向被保留最低位为偶数（$0$）的邻点取齐：

@!mdl-numerical-stability-conditioning-formats-1

@!numerical-stability-conditioning-spacing
:::

::: {.slide title="小梯度更新何时彻底消失"}
[Floating-Point Arithmetic]{.kicker}

虽然乘除满足相对模型 $\mathrm{fl}(x \odot y) = (x \odot y)(1 + \delta)$，把小更新 $\Delta = -\eta g$ 加到权重 $w \in (2^e, 2^{e+1})$ 上时，只要 $|\eta g|$ 小于 $w$ 周围格距 $2^{e-p}$ 的一半，就会撞上尖锐的绝对截断：

$$\mathrm{fl}(w - \eta g) = w \qquad \text{whenever } |\eta g| < 2^{e-p-1} = u\,2^e \quad (\text{or } u/2 = 2^{-p-2} \text{ when decreasing from } w = 1)$$

@!mdl-numerical-stability-conditioning-overflow-underflow-and-small-updates

::: {.d2l-note .warn}
在 `bfloat16`（$p = 7$）中，$w = 1$ 处的权重忽略任何小于 $2^{-9} \approx 0.00195$ 的减量，在 $\eta g = 10^{-3}$ 时完全冻结。因此混合精度训练把更新累积到 **`fp32` 主权重副本**中（或使用无偏的**随机舍入**）。
:::
:::

::: {.slide title="平移不变性与最大平移 softmax"}
[Stable Softmax]{.kicker}

直接求值 $\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$ 时，只要任一 logit 超过 $\log(\text{max float})$（`fp16` 为 $11.09$，`fp32` 为 $88.72$，`fp64` 为 $709.78$）就会上溢。分子分母同乘 $e^{-c}$，softmax 对任意 $c \in \mathbb{R}$ 保持不变：

$$\mathrm{softmax}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z} - c\mathbf{1}), \qquad \mathrm{lse}(\mathbf{z}) = \log\sum_{j=1}^n e^{z_j} = c + \log\sum_{j=1}^n e^{z_j - c}$$

@!numerical-stability-conditioning-stable-softmax

- **为什么 $c = \max_j z_j$ 最优：** 每个平移后的指数满足 $z_j - c \le 0$（上溢不可能），同时最大项为 $e^0 = 1$，分母之和落在 $[1, n]$ 内（分母下溢为零不可能）。
:::

::: {.slide title="作为软最大三明治的 Log-Sum-Exp"}
[Stable Softmax]{.kicker}

::: {.cols .vc}
::: {.col}
在 $\mathrm{lse}(\mathbf{z}) = c + \log\sum_{j=1}^n e^{z_j - c}$ 中取 $c = \max_j z_j$，即可证明 $\mathrm{lse}(\mathbf{z})$ 是硬最大值的光滑上包络：

$$\max_{1 \le j \le n} z_j \;\le\; \mathrm{lse}(\mathbf{z}) \;\le\; \max_{1 \le j \le n} z_j + \log n$$

- **证明：** 由于每个 $e^{z_j - c} \in (0, 1]$ 且最大项等于 $1$，和落在 $[1, n]$ 内，其对数落在 $[0, \log n]$ 内。
- **梯度与交叉熵：** $\nabla\mathrm{lse}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z})$；对 $n = 2$ 且 $\mathbf{z} = (0, t)$，$\mathrm{lse}(0, t) = \log(1 + e^t)$ 正是 **softplus** 激活（与 $\mathrm{ReLU}(t) = \max(0, t)$ 相差不超过 $\log 2 \approx 0.693$）。
:::

::: {.col .fig}
![](../img/mdl-opt-softplus-max.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为避免舍入损失给 log-softmax 加括号"}
[Stable Softmax]{.kicker}

为计算对数概率 $\log\mathrm{softmax}(\mathbf{z})_i$ 而不使小概率下溢，比较两个代数上等价的公式，取 $c = \max_j z_j$ 与 $s = \log\sum_{j=1}^n e^{z_j - c} \in [0, \log n]$：

$$\text{Stable:}\quad (z_i - c) - s \qquad \text{vs.} \qquad \text{Naive subtraction:}\quad z_i - \underbrace{(c + s)}_{\mathrm{lse}(\mathbf{z})}$$

@!numerical-stability-conditioning-logsumexp

- **$z_i - \mathrm{lse}(\mathbf{z})$ 在哪里丢失了精度？** 在 $c = 1002$ 附近，`fp32` 网格点相距 $2^{-14} \approx 6.1 \times 10^{-5}$。形成 $c + s = 1002.4076$ 时，$s$ 被舍入到 $1002$ 的粗糙网格，在 $z_i$ 被减去之前就损失了 $1.32 \times 10^{-5}$。
:::

::: {.slide title="从 logits 计算交叉熵对概率下溢" only="pytorch"}
[Stable Softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$（真实标签 $y = 0$）上，精确损失为 $\log(1 + e^t) \approx t$。若先计算 `softmax` 概率，$p_0 \approx e^{-t}$ 在 $t = 87.3$ 之上下溢为次正规数，在 $t = 104$ 处下溢为 $0$：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
在 $t = 103$ 时，PyTorch 把 $e^{-103} \approx 1.32 \times 2^{-149}$ 舍入到最小的 `fp32` 次正规数 $2^{-149}$（只留 1 个比特），返回 $149\log 2 = 103.2789$。在 $t = 104$ 时，$p_0 = 0$，$-\log p_0 = \infty$，而作用于 logits 的 `F.cross_entropy` 是精确的。
:::
:::

::: {.slide title="从 logits 计算交叉熵对概率下溢" only="mxnet"}
[Stable Softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$（真实标签 $y = 0$）上，精确损失为 $\log(1 + e^t) \approx t$。若先计算 `softmax` 概率，$p_0 \approx e^{-t}$ 在 $t > 87.3$ 时跌破 `fp32` 正规极限：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
由于 MXNet 把次正规的指数结果直接冲刷为 $0$，中间概率 $p_0$ 消失，$-\log p_0$ 已在 $t = 103$ 时爆炸为 `inf`，而 `-npx.log_softmax(logits)` 保持精确。
:::
:::

::: {.slide title="从 logits 计算交叉熵对概率下溢" only="tensorflow"}
[Stable Softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$（真实标签 $y = 0$）上，精确损失为 $\log(1 + e^t) \approx t$。比较直接的 logit 交叉熵与概率交叉熵：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
TensorFlow 把次正规概率冲刷为 $0$（$t = 103$ 时为 `inf`）。更糟的是，Keras 在 `from_logits=False` 时把概率裁剪到 $10^{-7}$，损失冻结在 $-\log 10^{-7} = 16.1181$，对所有 $t > 16$ **梯度为零**。
:::
:::

::: {.slide title="从 logits 计算交叉熵对概率下溢" only="jax"}
[Stable Softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$（真实标签 $y = 0$）上，精确损失为 $\log(1 + e^t) \approx t$。若先计算 `softmax` 概率，$p_0 \approx e^{-t}$ 在 $t > 87.3$ 时跌破 `fp32` 正规范围：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
由于 XLA 把次正规浮点值冲刷为零，`jax.nn.softmax` 已在 $t = 103$ 时返回 $p_0 = 0$、$-\log p_0 = \infty$，而作用于原始 logits 的 `optax.softmax_cross_entropy_with_integer_labels` 是精确的。
:::
:::

::: {.slide title="数学函数的相对条件数"}
[Catastrophic Cancellation]{.kicker}

为区分坏算法与本质上敏感的数学问题，**相对条件数** $\kappa_f(x)$ 度量小的相对输入扰动 $\delta$ 被放大的因子：$\frac{f(x(1+\delta)) - f(x)}{f(x)} \approx \frac{x f'(x)}{f(x)}\delta$：

$$\kappa_f(x) = \left|\frac{x\,f'(x)}{f(x)}\right|, \qquad \text{and for subtraction } f(a, b) = a - b:\quad \kappa_{-}(a, b) = \frac{|a| + |b|}{|a - b|}$$

| 数学问题 $f$ | 相对条件数 $\kappa_f$ | 敏感情形 |
| :--- | :--- | :--- |
| **减法** $a - b$ | $(|a| + |b|) / |a - b|$ | $a \approx b$ 时病态（**灾难性抵消**） |
| **平移对数** $\log(1 + x)$ | $\left|\frac{x}{(1+x)\log(1+x)}\right|$ | $x = 0$ 附近良态（$x \to 0$ 时 $\kappa_f \to 1$） |
| **指数** $e^x$ | $|x|$ | $|x|$ 大时病态（$x$ 的绝对误差 → 相对误差） |
| **样本方差**（均值 $m$，标准差 $s$） | $\le 2(1 + |m|/s)$ | $s \ll |m|$ 时损失约 $\log_{10}(|m|/s)$ 位数字 |
:::

::: {.slide title="区分不稳定算法与难问题"}
[Catastrophic Cancellation]{.kicker}

::: {.cols .vc}
::: {.col}
- **良态问题：** $f(x) = \log(1 + x)$ 在 $x = 0$ 附近有 $\kappa_f(x) = \left|\frac{x}{(1+x)\log(1+x)}\right| \to 1$。
- **不稳定的中间弯路：** 在 `fp32` 中于 $x = 10^{-8}$ 处求值 `log(1.0 + x)`，舍入得 $y = \mathrm{fl}(1 + 10^{-8}) = 1.0$，而 $\log(y)$ 在 $y = 1$ 附近有 $\kappa_{\log}(y) = 1/|\log y| = 10^8$，把 $10^{-8}$ 的舍入误差放大为 $100\%$ 的误差。
- **直接级数（`log1p`）：** 直接求值 $x - x^2/2 + \cdots$，达到全机器精度。
:::

::: {.col .fig .big}
@fig:ch35-opt-log1p-detour
:::
:::
:::

::: {.slide title="Sterbenz 引理与存储输入中的抵消"}
[Catastrophic Cancellation]{.kicker}

对两个几乎相等的 `fp32` 数 $a = 1.0002344$ 与 $b = 1.0002341$（真实差 $3.0 \times 10^{-7}$）做减法，返回 $2.384 \times 10^{-7}$——误差 20%：

@!numerical-stability-conditioning-log1p

- **Sterbenz 引理（1974）：** 只要两个浮点数满足 $b/2 \le a \le 2b$，其差 $a - b$ 就*精确可表示*，零舍入误差。
- **为什么结果仍偏差 20%：** 减法运算本身零误差；它只是把共享的高位比特抵消掉，暴露出 $a$ 与 $b$ 最初存储到 $2^{-23} \approx 1.19 \times 10^{-7}$ 网格上时已犯下的舍入误差。
:::

::: {.slide title="有限差分中的截断与抵消" layout="tall-output"}
[Catastrophic Cancellation]{.kicker}

在用前向差分 $\frac{f(x + h) - f(x)}{h}$ 做数值梯度检查时，我们无法代数地消除对几乎相等的数的减法：

$$\text{Total Error}(h) \;\approx\; \underbrace{\frac{h}{2}\,|f''(x)|}_{\text{Taylor truncation error}} \;+\; \underbrace{\frac{2u\,|f(x)|}{h}}_{\text{cancellation of rounding noise}}$$

::: {.cols .vc}
::: {.col}
@!mdl-numerical-stability-conditioning-subtraction-of-nearly-equal-numbers-1
:::

::: {.col}
- **最优步长 $h^\star = 2\sqrt{\frac{u|f(x)|}{|f''(x)|}}$：** 最小化该和得到最小误差 $\approx 2\sqrt{u|f(x)f''(x)|} \propto \sqrt{u}$，只保留格式的**一半位数**（`fp64` 中 $h^\star \approx 10^{-8}$ 时约 8 位，`fp32` 中 $h^\star \approx 5 \times 10^{-4}$ 时约 3.5 位）。
:::
:::
:::

::: {.slide title="为什么朴素的方差公式把条件数平方"}
[Catastrophic Cancellation]{.kicker}

归一化层与数据管线持续计算样本方差 $s^2 = \frac{1}{N}\sum_{i=1}^N (x_i - m)^2$。当离散度 $s$ 相对均值 $|m|$ 很小时，比较问题固有的敏感性与教科书单趟公式：

$$\text{Two-Pass:}\quad \frac{1}{N}\sum_{i=1}^N (x_i - m)^2 \qquad \text{vs.} \qquad \text{Naive One-Pass:}\quad \frac{1}{N}\sum_{i=1}^N x_i^2 - m^2$$

- **方差问题的条件数：** 以 $|\delta_i| \le u$ 扰动每个输入 $x_i \mapsto x_i(1 + \delta_i)$，方差改变 $\frac{2}{N}\sum_i (x_i - m)x_i\delta_i$，相对条件数为 $\kappa_{\mathrm{var}} \le 2(1 + |m|/s) \approx 2|m|/s$。对 `fp64`（$u \approx 1.1 \times 10^{-16}$）中 $m = 10^9, s = 1$，问题允许约 7 位准确数字（$\kappa_{\mathrm{var}} u \approx 2 \times 10^{-7}$）。
- **$\frac{1}{N}\sum x_i^2 - m^2$ 中的灾难性抵消：** 两项的量级都约为 $m^2 = 10^{18}$，而其差为 $s^2 = 1$，减法条件数为 $\frac{2m^2}{s^2} = 2 \times 10^{18} > 1/u$，**把条件数平方**，每一位都被摧毁。
:::

::: {.slide title="Welford 的稳定单趟方差递推"}
[Catastrophic Cancellation]{.kicker}

::: {.cols .vc}
::: {.col}
**Welford 算法（1962）**在单趟流式更新中维护运行均值 $m_k$ 与居中平方和 $M_k = \sum_{i=1}^k(x_i - m_k)^2$：

$$d_k = x_k - m_{k-1}, \quad m_k = m_{k-1} + \frac{d_k}{k}, \quad M_k = M_{k-1} + d_k(x_k - m_k)$$

- **零抵消：** 每个增量 $d_k(x_k - m_k)$ 都是 $s^2 = O(1)$ 尺度的居中偏差，而非 $m^2 = 10^{18}$，达到最优误差 $O(u|m|/s)$。
:::

::: {.col .fig}
@fig:ch35-opt-welford-vs-naive
:::
:::
:::

::: {.slide title="朴素方差与 Welford 在均值 10⁹ 处的对比"}
[Catastrophic Cancellation]{.kicker}

对取自 $\mathcal{N}(10^9, 1)$ 的 $N = 10^5$ 个 `fp64` 样本，比较朴素单趟 $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$、Welford 单趟递推与两趟参照：

@!numerical-stability-conditioning-welford

- 因为 $10^{18} \in [2^{59}, 2^{60})$，相邻 `fp64` 数相距 $2^{59-52} = 128$——所以朴素公式只能返回 $128$ 的整数倍（常常为 $0$ 或负数），而 Welford 与两趟参照吻合到 7 位以上。
:::

::: {.slide title="求和顺序：从左到右对成对树"}
[Summation Stability]{.kicker}

浮点下加法不满足结合律：对 $n$ 个数求和时，累积树决定每项经历多少次舍入：

$$\text{Left-to-Right Error} \le (n - 1)\,u\sum_{i=1}^n |x_i| \qquad \text{vs.} \qquad \text{Pairwise Tree Error} \le (\log_2 n)\,u\sum_{i=1}^n |x_i|$$

@!mdl-numerical-stability-conditioning-summation-order

- **为什么对 $10^7$ 个 $0.1$ 从左到右漂移 $+8.8\%$：** 一旦运行中的 `fp32` 和越过 $2^{19} = 524{,}288$，格距为 $1/16 = 0.0625$，于是每个 $+0.1$ 向上舍入到两个格距（$+0.125$）。成对求和保持部分和尺度相同，把误差界削减 $O(n / \log_2 n)$。
:::

::: {.slide title="线性方程组的几何条件数"}
[Matrix Conditioning]{.kicker}

::: {.cols .vc}
::: {.col}
考虑求解线性方程组 $\mathbf{A}\mathbf{x} = \mathbf{b}$，其中两个方程 $x_1 + x_2 = 2$ 与 $x_1 + 1.0001\,x_2 = 2.0001$ 表示两条相交于 $\mathbf{x} = (1, 1)$ 的近乎平行的直线：

$$\mathbf{A} = \begin{pmatrix} 1 & 1 \\ 1 & 1.0001 \end{pmatrix}, \;\; \kappa(\mathbf{A}) \approx 4 \times 10^4$$

- **极端敏感：** 把 $b_2$ 扰动 $+10^{-4}$（数据相对变化 $3.5 \times 10^{-5}$）就把交点移到 $\hat{\mathbf{x}} = (0, 2)$，**前向误差 100%**。
- **前向对后向误差：** 对原方程组，$\hat{\mathbf{x}} = (0, 2)$ 有 100% 的**前向误差**，但其**后向误差**（使 $\hat{\mathbf{x}}$ 成为精确解的最小相对数据扰动）只有 $3.5 \times 10^{-5}$。
:::

::: {.col .fig}
![](../img/mdl-opt-two-lines.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="后向误差、残差与后向稳定性"}
[Matrix Conditioning]{.kicker}

$\mathbf{A}\mathbf{x} = \mathbf{b}$ 的算法是**后向稳定的**，若其计算解 $\hat{\mathbf{x}}$ 恰是邻近系统 $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ 的精确解，相对后向误差 $\omega = \|\Delta\mathbf{A}\|_2 / \|\mathbf{A}\|_2 = O(u)$：

- **由残差 $\mathbf{r} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}}$ 给出的后向误差精确公式：**
  - 任何满足 $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ 的扰动都必须有 $\Delta\mathbf{A}\hat{\mathbf{x}} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} = \mathbf{r}$，故 $\|\mathbf{r}\|_2 \le \|\Delta\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2$。
  - 秩一扰动 $\Delta\mathbf{A}^\star = \frac{\mathbf{r}\hat{\mathbf{x}}^\top}{\|\hat{\mathbf{x}}\|_2^2}$ 达到等号，谱范数 $\|\Delta\mathbf{A}^\star\|_2 = \frac{\|\mathbf{r}\|_2}{\|\hat{\mathbf{x}}\|_2}$，给出精确的相对后向误差：
    $$\omega = \min_{(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}} \frac{\|\Delta\mathbf{A}\|_2}{\|\mathbf{A}\|_2} = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2}$$
- **求解器质量的证书：** 小的相对残差 $\omega \approx u$ 证明求解器把工作做到了机器精度，无论前向误差有多大。
:::

::: {.slide title="前向误差界与丢失位数法则"}
[Matrix Conditioning]{.kicker}

::: {.cols .vc}
::: {.col}
取相对后向误差 $\omega = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\|\hat{\mathbf{x}}\|_2}$ 与 $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$：

$$\frac{\|\hat{\mathbf{x}} - \mathbf{x}\|_2}{\|\hat{\mathbf{x}}\|_2} \le \kappa(\mathbf{A})\,\omega$$

- **丢失位数经验法则：** 对任何后向稳定的求解器（$\omega \approx u$），$\hat{\mathbf{x}}$ 保留约 $\log_{10}(1/u) - \log_{10}\kappa(\mathbf{A})$ 位准确十进制数字。
:::

::: {.col .fig}
@fig:ch35-opt-backward-forward-error
:::
:::
:::

::: {.slide title="在希尔伯特矩阵上为求解器开脱"}
[Matrix Conditioning]{.kicker}

希尔伯特矩阵 $H_{ij} = \frac{1}{i + j - 1}$ 的 $\kappa(\mathbf{H})$ 以 $O\big((1 + \sqrt{2})^{4n}/\sqrt{n}\big)$ 增长。在 `fp64` 中与精确有理算术（`Fraction`）中求解 $\mathbf{H}\mathbf{x} = \mathbf{b}$（$\mathbf{b} = \mathbf{H}\mathbf{1}$，真解 $\mathbf{1}$），揭示位数究竟在哪里丢失：

@!numerical-stability-conditioning-hilbert

- 在 $n = 12$（$\kappa \approx 1.7 \times 10^{16}$）时，`np.linalg.solve` 的后向误差 $\omega \approx 10^{-16}$，而对存储的 `fp64` 系统做*精确*有理求解仍偏差 $\mathbf{1}$ 达 $14\%$，与 30% 的前向误差同量级：位数在 $\mathbf{b} = \mathbf{H}\mathbf{1}$ 被舍入到 `fp64` 时就已丢失。
:::

::: {.slide title="正规方程为何把 κ(A) 平方"}
[Least-Squares Conditioning]{.kicker}

为求解线性最小二乘 $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$（$\mathbf{A} \in \mathbb{R}^{n \times d}$ 满列秩），形成正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 会把奇异值平方 $\sigma_i(\mathbf{A}^\top\mathbf{A}) = \sigma_i(\mathbf{A})^2$，从而**把条件数平方**：

$$\kappa(\mathbf{A}^\top\mathbf{A}) = \frac{\sigma_1(\mathbf{A})^2}{\sigma_d(\mathbf{A})^2} = \kappa(\mathbf{A})^2 \implies \text{loses } 2\log_{10}\kappa(\mathbf{A}) \text{ digits instead of } \log_{10}\kappa(\mathbf{A})$$

@!numerical-stability-conditioning-normal-equations

- 在 `fp64` 中 $\kappa(\mathbf{A}) = 10^6$ 时，求解 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 有 $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$，只保留约 5 位数字；而 SVD/QR（`np.linalg.lstsq`）直接作用于 $\mathbf{A}$，保留约 11–12 位。
:::

::: {.slide title="岭正则化抬升谱的下限"}
[Regularization & Conditioning]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\kappa(\mathbf{A})$ 本身巨大时，任何求解算法都无法阻止数据噪声的放大；我们必须对问题正则化。加入 $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$ 把 $\mathbf{A}^\top\mathbf{A}$ 的每个特征值抬高 $\lambda > 0$：

$$\kappa(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I}) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$$

- **SVD 滤波因子：** 取 $\mathbf{w}_0 = \mathbf{A}^+\mathbf{b}$，
  $$\mathbf{w}_\lambda = \sum_{i=1}^d \frac{\sigma_i^2}{\sigma_i^2 + \lambda}\,(\mathbf{v}_i^\top\mathbf{w}_0)\,\mathbf{v}_i$$
  岭正则化抑制噪声方向（$\sigma_i^2 \ll \lambda$），同时保留强方向（$\sigma_i^2 \gg \lambda$）。
:::

::: {.col .fig}
@fig:mdl-opt-conditioning-ellipse
:::
:::
:::

::: {.slide title="岭正则化如何同时加速梯度下降"}
[Regularization & Conditioning]{.kicker}

条件数 $\kappa(\lambda) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ 同时支配线性求解的数值敏感性与梯度下降在 $\eta^\star = \frac{2}{L + \mu}$ 下的迭代数 $k \le \big\lceil\frac{\kappa(\lambda)}{2}\log\frac{1}{\mathrm{tol}}\big\rceil$：

@!numerical-stability-conditioning-ridge

- 在本章基准 $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$（未正则化真最小化子 $\mathbf{w}_0 = (1, 1)$）上，取 $\lambda = 100$ 把 $\kappa$ 从 $1000$ 降到 $10.9$，把 GD 步数从 $6{,}908$ 削到 $76$——偏差代价是平坦坐标按滤波因子 $\frac{1}{1 + 100} \approx 0.0099$ 收缩。
:::

::: {.slide title="条件数与 GD 步数的双对数缩放"}
[Regularization & Conditioning]{.kicker}

在 $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ 上把 $\lambda$ 从 $10^{-2}$ 扫到 $10^3$，可见达到 $10^{-6}$ 相对误差的 GD 迭代数在三个数量级上紧跟 $\kappa(\lambda) = \frac{1000 + \lambda}{1 + \lambda}$：

@!mdl-numerical-stability-conditioning-ridge-regularization-and-conditioning-1

- 两条曲线在双对数坐标下保持平行，相隔常数因子 $\tfrac12\ln(10^6) \approx 6.9$ 步（每单位 $\kappa$）。
:::

::: {.slide title="概念自检：精度、抵消与 κ"}
[Concept Check]{.kicker}

检验你对浮点算术、抵消与条件数的掌握：

1. 一个参数为 $w = 1.0$，梯度下降施加更新 $\eta g = 10^{-3}$。存储的参数在 `bfloat16`（$p = 7$）中会改变吗？`fp16`（$p = 10$）中呢？
2. 在 `fp64`（$u \approx 1.1 \times 10^{-16}$）中，为什么单趟方差公式 $\frac{1}{N}\sum x_i^2 - m^2$ 对均值 $m = 10^9$、标准差 $s = 1$ 的数据彻底失败，而 Welford 单趟算法能保住约 7 位数字？
3. 若设计矩阵 $\mathbf{A}$ 的条件数为 $\kappa(\mathbf{A}) = 10^6$ 且残差为零，正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 与 QR/SVD 在 `fp64`（约 16 位数字）中各保住多少位准确十进制数字？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1) `bfloat16`：不会。** 从 $w = 1$ 减小需要 $|\eta g| > 2^{-p-2} = 2^{-9} \approx 0.00195 > 10^{-3}$，故 $\mathrm{fl}(1 - 10^{-3}) = 1$。**`fp16`：会。** 其 $1$ 之下的阈值是 $2^{-12} \approx 2.44 \times 10^{-4} < 10^{-3}$，步进到 $0.99902$。**(2)** 方差问题有 $\kappa_{\mathrm{var}} \approx 2|m|/s = 2 \times 10^9$，损失 `fp64` 16 位数字中的 9 位（Welford 保住约 7 位）。朴素公式对两个量级 $m^2 = 10^{18}$ 的数做减法，把条件因子平方为 $2m^2/s^2 = 2 \times 10^{18} > 1/u$（格距 128）。**(3) 正规方程**把 $\kappa$ 平方为 $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$，保留约 $16 - 12 = \mathbf{4\text{ 位}}$。**QR/SVD** 直接作用于 $\mathbf{A}$（$\kappa = 10^6$），保留约 $16 - 6 = \mathbf{10\text{ 位}}$。
:::
:::

::: {.slide title="小结：数值稳定性与条件数"}
[Key Takeaways]{.kicker}

| 现象 / 任务 | 朴素 / 不稳定路线 | 数值失败模式 | 稳定算法 / 补救 |
| :--- | :--- | :--- | :--- |
| **低精度更新** | `bf16`/`fp16` 中直接更新权重 | $|\eta g| < u\,2^e$ 时 $\mathrm{fl}(w - \eta g) = w$ | `fp32` 主权重 + 损失缩放 / 随机舍入 |
| **Softmax 与 Log-Sum-Exp** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ 与 $\log\sum_j e^{z_j}$ | $z_i > 88.7$（`fp32`）时 $e^{z_i} \to \infty$（`NaN`） | 最大平移 $c = \max_j z_j$：$\mathrm{lse}(\mathbf{z}) = c + \log\sum_j e^{z_j - c}$ |
| **交叉熵损失** | $-\log(\mathrm{softmax}(\mathbf{z})_y)$ | $p_y \to 0 \implies -\log p_y = \infty$ | 融合 logit 损失 $(c - z_y) + \log\sum_j e^{z_j - c}$ |
| **近零与方差** | $\log(1 + x)$ 与 $\frac{1}{N}\sum x_i^2 - m^2$ | 灾难性抵消（$\kappa \to \kappa^2$） | `log1p(x)` 与 Welford 居中递推 $M_k = M_{k-1} + d_k(x_k - m_k)$ |
| **大数组求和** | 从左到右循环 $\sum_{i=1}^n x_i$ | 误差线性增长：$(n-1)u\sum |x_i|$ | 成对树求和（$u\log_2 n\sum|x_i|$）或 Kahan 补偿 |
| **最小二乘与岭** | 正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ | 把条件数平方 $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | QR/SVD（`lstsq`）+ 岭阻尼 $\kappa = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ |
:::



















