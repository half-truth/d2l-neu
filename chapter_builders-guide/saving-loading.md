```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 保存、加载与预训练权重
:label:`sec_read_write`

一个训练好的神经网络出奇地脆弱：它只存在于训练它的那个进程的内存里。那个进程终止的一刻（无论因为脚本跑完、出错、撞上服务器的电源线，还是跑在可抢占的云实例上），每个学到的权重都会消失，除非已保存到磁盘。对前几章的玩具模型，丢失进度只损失几分钟；在现代规模下，它可能抹掉数周的算力，而硬件故障并非罕见的意外，而是日常。在用至多 16,384 块 GPU 预训练 Llama 3 405B 的 54 天窗口里，Meta 记录了 419 次意外中断，大约每三小时一次 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`。没有可靠的检查点与恢复，这种规模的训练根本无法完成。

保存权重还有第二个同样普遍的用途：分享训练好的模型，让他人无需从头训练即可做推理或微调（:numref:`sec_fine_tuning`）。两种工作流引出同样的实际问题：到底什么该存到磁盘、哪些文件格式加载起来是安全的、以及如何验证权重与我们的架构匹配？

*存什么*的答案直接来自 :numref:`sec_parameters`。模型由代码加状态组成：代码定义架构与前向传播，而*状态*是训练产生的命名张量（参数与缓冲 alike）的集合。我们只序列化状态——名字到张量的映射——并在代码中实例化架构、把这些张量装回去来重建模型。恢复中断的训练还需要更多：除模型权重外，必须保存优化器状态（如 Adam 的滚动动量）、随机数生成器状态、步计数器与架构配置，使训练检查点比推理权重文件大好几倍。

在这一动手实践的章节里，我们先检视并序列化模型状态，然后把不安全的 pickle 文件与安全的 `safetensors` 格式对比，构建一个能逐位恢复的原子训练检查点，最后把预训练的 ResNet-50 权重载入修改后的架构、同时核查缺失与意外键。

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab mxnet
import json
import os
import struct
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from safetensors.numpy import load_file, save_file
npx.set_np()
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab pytorch
import json
import os
import struct
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, ResNet50_Weights
from safetensors.torch import load_file, save_file
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab tensorflow
import json
import struct
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
import tensorflow as tf
from safetensors.tensorflow import load_file, save_file
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #saving-loading-saving-loading-and-pretrained-weights-1}
%%tab jax
import json
import orbax.checkpoint as ocp
import os
import struct
from collections import Counter
from d2l.nnx_resnet import ResNet50
from dataclasses import asdict, dataclass
from flax import traverse_util
from safetensors.flax import load_file, save_file
```

## 模型状态

模型包含几十到几百个张量，保存它需要存储一个从名字到张量的映射。每个框架都通过遍历模块树（:numref:`sec_model_construction`）自动生成这一映射，把每个张量按其相对根的路径作为键。下面检视一个简单的单隐藏层（256 单元）MLP 的状态。

:begin_tab:`mxnet, pytorch`
`collect_params()` 与 `state_dict()` 把点分路径（`hidden.weight`、`output.bias`）映射到参数与缓冲：
:end_tab:

:begin_tab:`tensorflow`
`net.weights` 列出携带其层树 `path` 的变量（`mlp/hidden/kernel`），用显式的 `name=` 参数保持路径确定：
:end_tab:

:begin_tab:`jax`
`nnx.state` 返回以模块属性路径为键的嵌套状态树（`hidden.kernel`、`output.bias`）：
:end_tab:
```{.python .input #saving-loading-state-not-code-2}
%%tab mxnet
class MLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Dense(256, activation='relu', in_units=20)
        self.output = nn.Dense(10, in_units=256)

    def forward(self, x):
        return self.output(self.hidden(x))

net = MLP()
net.initialize()
X = mnp.random.uniform(size=(2, 20))
Y = net(X)
{name: p.shape for name, p in net.collect_params().items()}
```

```{.python .input #saving-loading-state-not-code-2}
%%tab pytorch
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        return self.output(F.relu(self.hidden(x)))

net = MLP()
X = torch.randn(2, 20)
Y = net(X)
{name: tuple(t.shape) for name, t in net.state_dict().items()}
```

```{.python .input #saving-loading-state-not-code-2}
%%tab tensorflow
class MLP(tf.keras.Model):
    def __init__(self):
        super().__init__(name='mlp')
        self.hidden = tf.keras.layers.Dense(256, name='hidden')
        self.out = tf.keras.layers.Dense(10, name='output')

    def call(self, x):
        return self.out(tf.nn.relu(self.hidden(x)))

net = MLP()
X = tf.random.normal((2, 20))
Y = net(X)
{v.path: tuple(v.shape) for v in net.weights}
```

```{.python .input #saving-loading-state-not-code-2}
%%tab jax
class MLP(nnx.Module):
    def __init__(self, rngs):
        self.hidden = nnx.Linear(20, 256, rngs=rngs)
        self.output = nnx.Linear(256, 10, rngs=rngs)

    def __call__(self, x):
        return self.output(nnx.relu(self.hidden(x)))

net = MLP(nnx.Rngs(d2l.get_key()))
X = jax.random.normal(d2l.get_key(), (2, 20))
Y = net(X)
params = nnx.state(net, nnx.Param)
[(path, tuple(value.shape)) for path, value in params.flat_state()]
```

注意，这个状态字典记录的只有名字、形状与数值，再无其他。其中找不到 `MLP` 类、它的前向逻辑或激活函数的任何痕迹。因此恢复模型需要用 Python 代码重建完全匹配的名字与形状：即便计算的是同一函数，仅把属性从 `output` 改名为 `head` 就会破坏映射。本节稍后展示如何捕获并诊断这类不匹配。

## Pickle 与 safetensors

当检查点文件从不离开你自己的磁盘时，几乎任何序列化格式都够用。然而一旦你从公共仓库下载预训练权重、或接受别人给的检查点，安全问题就出现了：加载那个文件会在你的机器上执行任意代码吗？不幸的是，用 Python 的默认序列化格式，答案是会。

### 加载即执行代码

Python 内置的 `pickle` 模块不存储被动数据：它存储一段重建 Python 对象的字节码程序，而反序列化会*执行*该程序，允许它调用任何可导入的函数。任何类都可以经 `__reduce__` 定制 pickle 执行什么——返回一个可调用对象及其参数。下面的 `Tripwire` 例子无害地调用 `print`；恶意检查点也可以同样轻松地调用 `os.system`。

```{.python .input #saving-loading-code-execution-on-load-1}
class Tripwire:
    def __reduce__(self):  # pickle calls print(...) to rebuild the object
        return (print, ('*** payload executed while loading ***',))
```

:begin_tab:`mxnet, tensorflow, jax`
NumPy 在保存非原始的 Python 对象时使用 `pickle`；以 `allow_pickle=True` 加载会立即执行载荷：
:end_tab:

:begin_tab:`pytorch`
`torch.save` 写出 pickle 归档；以 `weights_only=False` 加载（PyTorch 2.6 之前的默认值）会立即执行载荷：
:end_tab:
```{.python .input #saving-loading-safetensors-the-interchange-format-1}
%%tab mxnet, tensorflow, jax
np.save('tripwire.npy', np.array(Tripwire(), dtype=object))  # pickled
_ = np.load('tripwire.npy', allow_pickle=True)  # the payload runs here
```

```{.python .input #saving-loading-safetensors-the-interchange-format-1}
%%tab pytorch
torch.save(Tripwire(), 'tripwire.pt')
_ = torch.load('tripwire.pt', weights_only=False)  # the payload runs here
```

默认情况下，加载器拒绝任意 Python 对象：

:begin_tab:`mxnet, tensorflow, jax`
除非 `allow_pickle=True`，`np.load` 拒绝 pickle。
:end_tab:

:begin_tab:`pytorch`
自 PyTorch 2.6 起，`torch.load` 默认 `weights_only=True`。
:end_tab:

```{.python .input #saving-loading-safetensors-the-interchange-format-2}
%%tab mxnet, tensorflow, jax
try:
    np.load('tripwire.npy')  # allow_pickle=False, the default
except ValueError as e:
    print(type(e).__name__, e)
```

```{.python .input #saving-loading-safetensors-the-interchange-format-2}
%%tab pytorch
try:
    torch.load('tripwire.pt')  # weights_only=True, the default
except Exception as e:
    print(type(e).__name__, str(e).split('.')[0])
```

受限反序列化器的保护程度取决于其白名单没有 bug，而历史上的漏洞甚至绕过硬化的受限加载器。一个根本*无法*编码可执行指令的文件格式，从设计上就消除了整个攻击面。

:begin_tab:`pytorch`
PyTorch 的 `weights_only` 模式就是这样一个受限加载器。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 自有的检查点与 Keras 的 `.weights.h5` 文件不含 pickle。整模型的 `.keras` 归档可以携带代码——`Lambda` 层的函数——除非我们传 `safe_mode=False`，否则 Keras 拒绝运行它。
:end_tab:

### safetensors 格式

*safetensors* 格式只存储原始张量数据与元数据——绝不存储代码。其二进制布局只有三个连续段（:numref:`fig_bg_safetensors_layout`）：一个给出头部长度的 8 字节小端整数、一个把每个张量名映射到其 dtype、形状与字节偏移的 UTF-8 JSON 头、以及背靠背打包的原始张量缓冲。加载执行零代码；读取器只验证 JSON 头、并检查每个字节区间都落在文件之内。作为额外的系统红利，预知精确的字节偏移使得内存映射（`mmap`）与对单个张量的随机访问成为可能，无需读取整个文件。框架无关且快速，safetensors 已成为 Hugging Face Hub 上标准的权重分发格式。

![下方 MLP 的 safetensors 文件作为一条字节带：8 字节长度、记录每个张量的 dtype、形状与字节范围的 JSON 头，以及背靠背、按名字顺序排列的四个张量的原始字节。数据下方的偏移即头部记录的范围。](../img/bg-safetensors-layout.svg)
:label:`fig_bg_safetensors_layout`

我们把 MLP 的状态保存到 `mlp.safetensors`，加载进一个新克隆，并验证两个实例产生相同的输出。

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab mxnet
state = {name: p.data().asnumpy() for name, p in net.collect_params().items()}
save_file(state, 'mlp.safetensors')
clone = MLP()
clone.load_dict({name: mnp.array(v)
                 for name, v in load_file('mlp.safetensors').items()})
(clone(X) == Y).all()
```

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab pytorch
save_file(net.state_dict(), 'mlp.safetensors')
clone = MLP()
clone.load_state_dict(load_file('mlp.safetensors'))
torch.equal(clone(X), Y)
```

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab tensorflow
save_file({v.path: v for v in net.weights}, 'mlp.safetensors')
clone = MLP()
clone(X)                                   # build the variables first
restored = load_file('mlp.safetensors')
for v in clone.weights:
    v.assign(restored[v.path])
bool(tf.reduce_all(clone(X) == Y))
```

```{.python .input #saving-loading-safetensors-the-interchange-format-3}
%%tab jax
def to_flat(tree):
    return {'.'.join(path): value
            for path, value in traverse_util.flatten_dict(tree).items()}

def from_flat(flat):
    return traverse_util.unflatten_dict(
        {tuple(name.split('.')): value for name, value in flat.items()})

save_file(to_flat(nnx.to_pure_dict(params)), 'mlp.safetensors')
clone = MLP(nnx.Rngs(d2l.get_key()))
clone_params = nnx.state(clone, nnx.Param)
nnx.replace_by_pure_dict(clone_params, from_flat(load_file('mlp.safetensors')))
nnx.update(clone, clone_params)
bool(jnp.array_equal(clone(X), Y))
```

这个往返是逐位精确的。更好的是，由于头部是固定偏移处的纯 JSON，我们只用 Python 标准库就能检视文件内容：

```{.python .input #saving-loading-safetensors-the-interchange-format-4}
with open('mlp.safetensors', 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]  # header length, little-endian
    header = json.loads(f.read(n))
print('header length:', n, 'bytes')
for name, entry in sorted(header.items(), key=lambda e: e[1]['data_offsets']):
    print(f"{name:18s} {entry['dtype']} {str(entry['shape']):10s} "
          f"bytes {entry['data_offsets']}")
```

Every byte interval equals the tensor's element count times 4 bytes (`F32` =
float32): the 256-entry hidden bias occupies the first 1,024 bytes, the
$256 \times 20 = 5{,}120$-entry hidden weight occupies the next 20,480 bytes,
and each block begins immediately where the previous one ends—pure tensor data
with zero hidden code.

For private scratch checkpoints on your own machine, native framework formats
are perfectly fine. Whenever weights cross a trust boundary—published to users
or downloaded from the web—use a code-free format like safetensors paired with a
cryptographic checksum so recipients can verify integrity.

## 训练检查点

裸的权重文件够推理用，但*不够*恢复训练。原因是有状态的优化。大多数现代深度学习运行使用 *Adam*（:numref:`sec_adam`），它跟踪两个逐参数的滚动平均（:numref:`sec_parameters`）：$\mathbf{m}$ 跟踪梯度 $\mathbf{g}$，$\mathbf{v}$ 跟踪其逐元素平方 $\mathbf{g} \odot \mathbf{g}$，沿平滑后的梯度（在近期梯度较大处按比例缩小）反方向更新每个参数：

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\,
\frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}} + \epsilon}.
$$
:eqlabel:`eq_saving_adam`

其中 $\eta$ 是学习率，$\epsilon$ 是小常数（通常 $10^{-8}$），除法与平方根逐元素作用，帽子符号表示补偿零初始化的偏差修正因子（:numref:`sec_adam` 中推导）。关键在于，$\mathbf{m}$ 与 $\mathbf{v}$ 编码了优化的历史：丢掉它们，Adam 的行为就像训练才刚刚开始。

真正可恢复的训练检查点因此要打包五个独立组件（:numref:`fig_bg_checkpoint_contents`）：(1) 模型状态（参数与缓冲），(2) 优化器状态（$\mathbf{m}$ 与 $\mathbf{v}$），(3) 随机数生成器状态，使小批量洗牌与 dropout 无缝继续，(4) 控制 Adam 偏差修正与任何学习率调度的步计数器，(5) 重建架构所需的模型配置。梯度被省略，因为下一步会立即重算。这留下 fp32 Adam 训练期间每参数 16 字节中的 12 字节（:numref:`sec_parameters`），即权重加两个动量，因此 80 亿参数模型的可恢复检查点重达 96 GB：是其 32 GB fp32 权重的三倍、16 GB bf16 推理文件的六倍（:numref:`sec_numerics`）。

![检查点文件的五个隔间，每个用箭头与恢复时对应的内容配对：模型状态对应权重，优化器状态对应 Adam 的两个滚动平均，RNG 状态对应数据顺序与 dropout，step 对应调度中的位置，config 对应架构。](../img/bg-checkpoint-contents.svg)
:label:`fig_bg_checkpoint_contents`

检查点还必须*崩溃安全*：原地覆写既有检查点，一旦任务在写入中途死掉，就有新旧两版全丢的风险。正确做法是写入临时文件，完成后用原子重命名盖到目的地，保证任何读者看到的要么是完整的旧检查点、要么是完整的新检查点。重命名保护的是进程崩溃。要挺过断电还需对文件与其目录各做一次 `os.fsync`，练习中会展开。

:begin_tab:`mxnet`
我们把 `.params`（模型）、`.states`（Trainer pickle——只从可信磁盘加载）与 `.json`（步数、配置与 NumPy RNG 状态）写到 `.tmp` 文件，再用 `os.replace` 逐个原子替换。每个文件的替换是原子的，但三件套不是：两次重命名之间崩溃会让新参数配旧优化器状态。练习构建一个关闭此缺口的清单。
:end_tab:

:begin_tab:`pytorch`
我们把模型状态、优化器状态、步数、`asdict(cfg)` 与 CPU/CUDA/`torch.Generator` 的 RNG 状态打包成一个与 `weights_only=True` 兼容的纯张量/原始类型字典，经 `.tmp` 文件与 `os.replace` 保存：
:end_tab:
```{.python .input #saving-loading-checkpointing-a-training-run-1}
%%tab mxnet
def save_checkpoint(prefix, model, trainer, step, cfg=None, rng=None):  #@save
    """Replace each component of a resumable MXNet checkpoint."""
    meta = {'step': step}
    if cfg is not None:
        meta['cfg'] = asdict(cfg)
    if rng is not None:                        # a NumPy random generator
        meta['rng'] = rng.bit_generator.state
    model.save_parameters(prefix + '.params.tmp')
    trainer.save_states(prefix + '.states.tmp')
    with open(prefix + '.json.tmp', 'w') as f:
        json.dump(meta, f)
    for ext in ('.params', '.states', '.json'):
        os.replace(prefix + ext + '.tmp', prefix + ext)

def load_checkpoint(prefix, model, trainer=None, rng=None):  #@save
    """Restore the state written by save_checkpoint; return the metadata."""
    model.load_parameters(prefix + '.params')
    if trainer is not None:
        trainer.load_states(prefix + '.states')
    with open(prefix + '.json') as f:
        meta = json.load(f)
    if rng is not None:
        rng.bit_generator.state = meta['rng']
    return meta
```

```{.python .input #saving-loading-checkpointing-a-training-run-1}
%%tab pytorch
def save_checkpoint(path, model, optimizer, step, cfg=None, rng=None):  #@save
    """Atomically write a resumable training checkpoint."""
    ckpt = {'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'step': step,
            'cpu_rng': torch.get_rng_state()}
    if cfg is not None:
        ckpt['cfg'] = asdict(cfg)
    if rng is not None:                        # a torch.Generator
        ckpt['rng'] = rng.get_state()
    if torch.cuda.is_available():
        ckpt['cuda_rng'] = torch.cuda.get_rng_state_all()
    tmp = path + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

def load_checkpoint(path, model, optimizer=None, rng=None):  #@save
    """Restore the state written by save_checkpoint; return the raw dict."""
    ckpt = torch.load(path, weights_only=True)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    if rng is not None:
        rng.set_state(ckpt['rng'])
    torch.set_rng_state(ckpt['cpu_rng'])
    if torch.cuda.is_available() and 'cuda_rng' in ckpt:
        torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    return ckpt
```

为测试检查点恢复，我们用 Adam（$\eta = 0.05$）在 20 维的 256 个噪声线性样本上训练一个 64 隐藏单元的小 MLP 回归器，并用一个以 0 播种、专用的随机生成器抽取 64 例的小批量，使小批量次序成为被检查点保存的状态的一部分。与 :numref:`sec_model_construction` 一样，`Config` 数据类捕获全部架构与训练超参数，使其直接随检查点旅行。

```{.python .input #saving-loading-training-checkpoints-1}
@dataclass
class Config:
    num_inputs: int = 20
    num_hiddens: int = 64
    num_outputs: int = 1
    batch_size: int = 64
    lr: float = 0.05
```

我们训练 200 步、写一个检查点，然后立即继续同一运行再走 5 步，构成不间断的 205 步基准。每次调用 `train` 在每个更新步之前记录小批量损失。

:begin_tab:`tensorflow`
`tf.train.Checkpoint` 把模型、优化器、步变量与 `tf.random.Generator` 打包成带编号的检查点文件（`run-tf-1`…），配一个 `.cfg.json` 配置文件。TensorFlow 在可见 GPU 时于 GPU 上运行这些运算，而在 GPU 上它不会以固定顺序累加偏置梯度各项，两次运行可能在末位上不同，因此 `train` 在 CPU 上运行：
:end_tab:

:begin_tab:`jax`
我们把模型状态树、优化器状态树、PRNG 键数组、步数与配置字典打包进一个字典，经 Orbax（`ocp.StandardCheckpointer`）原子保存：
:end_tab:

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab mxnet
def build(cfg):
    net = nn.Sequential()
    net.add(nn.Dense(cfg.num_hiddens, activation='relu',
                     in_units=cfg.num_inputs),
            nn.Dense(cfg.num_outputs, in_units=cfg.num_hiddens))
    net.initialize(init.Xavier())           # biases start at zero
    return net

cfg = Config()
data = mnp.random.normal(size=(256, cfg.num_inputs))
target = (data @ mnp.random.normal(size=(cfg.num_inputs, 1))
          + 0.1 * mnp.random.normal(size=(256, 1)))

def train(model, trainer, rng, num_steps):
    losses = []
    for _ in range(num_steps):
        idx = mnp.array(rng.integers(len(data), size=cfg.batch_size),
                        dtype='int32')
        with autograd.record():
            l = ((model(data[idx]) - target[idx]) ** 2).mean()
        l.backward()
        trainer.step(batch_size=1)           # the loss is already a mean
        losses.append(l)
    return [float(l) for l in losses]

net = build(cfg)
trainer = gluon.Trainer(net.collect_params(), 'adam',
                        {'learning_rate': cfg.lr})
rng = np.random.default_rng(0)              # draws the minibatches
train(net, trainer, rng, 200)
path = 'run-mx'
save_checkpoint(path, net, trainer, step=200, cfg=cfg, rng=rng)
uninterrupted = train(net, trainer, rng, 5)
```

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab pytorch
def build(cfg):
    net = nn.Sequential(nn.Linear(cfg.num_inputs, cfg.num_hiddens),
                        nn.ReLU(),
                        nn.Linear(cfg.num_hiddens, cfg.num_outputs))
    for layer in (net[0], net[2]):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net

cfg = Config()
data = torch.randn(256, cfg.num_inputs)
target = data @ torch.randn(cfg.num_inputs, 1) + 0.1 * torch.randn(256, 1)
loss = nn.MSELoss()

def train(model, opt, rng, num_steps):
    losses = []
    for _ in range(num_steps):
        idx = torch.randint(len(data), (cfg.batch_size,), generator=rng)
        opt.zero_grad()
        l = loss(model(data[idx]), target[idx])
        l.backward()
        opt.step()
        losses.append(l.detach())
    return [l.item() for l in losses]

net = build(cfg)
opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
rng = torch.Generator().manual_seed(0)      # draws the minibatches
train(net, opt, rng, 200)
path = 'run.pt'
save_checkpoint(path, net, opt, step=200, cfg=cfg, rng=rng)
uninterrupted = train(net, opt, rng, 5)
```

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab tensorflow
def build(cfg):
    net = tf.keras.Sequential([             # biases start at zero
        tf.keras.layers.Dense(cfg.num_hiddens, activation='relu',
                              kernel_initializer='glorot_uniform'),
        tf.keras.layers.Dense(cfg.num_outputs,
                              kernel_initializer='glorot_uniform')])
    net(tf.zeros((1, cfg.num_inputs)))          # build the variables
    return net

cfg = Config()
data = tf.random.normal((256, cfg.num_inputs))
target = (data @ tf.random.normal((cfg.num_inputs, 1))
          + 0.1 * tf.random.normal((256, 1)))
loss = tf.keras.losses.MeanSquaredError()

def train(model, opt, rng, num_steps):
    losses = []
    with tf.device('/CPU:0'):                   # bitwise repeatable
        for _ in range(num_steps):
            idx = rng.uniform((cfg.batch_size,), maxval=len(data),
                              dtype=tf.int32)
            with tf.GradientTape() as tape:
                l = loss(tf.gather(target, idx), model(tf.gather(data, idx)))
            opt.apply_gradients(zip(tape.gradient(l, model.trainable_variables),
                                    model.trainable_variables))
            losses.append(l)
    return [float(l) for l in losses]

net = build(cfg)
opt = tf.keras.optimizers.Adam(cfg.lr)
rng = tf.random.Generator.from_seed(0)      # draws the minibatches
train(net, opt, rng, 200)
ckpt = tf.train.Checkpoint(model=net, optimizer=opt, step=tf.Variable(200),
                           rng=rng)
path = ckpt.save('run-tf')                  # a numbered save: 'run-tf-1'
with open(path + '.cfg.json', 'w') as f:
    json.dump(asdict(cfg), f)
uninterrupted = train(net, opt, rng, 5)
```

```{.python .input #saving-loading-checkpointing-a-training-run-2}
%%tab jax
def build(cfg, rngs):
    xavier = nnx.initializers.xavier_uniform()  # biases start at zero
    return nnx.Sequential(
        nnx.Linear(cfg.num_inputs, cfg.num_hiddens, kernel_init=xavier,
                   rngs=rngs),
        nnx.relu,
        nnx.Linear(cfg.num_hiddens, cfg.num_outputs, kernel_init=xavier,
                   rngs=rngs))

def fresh_state(cfg):
    model = build(cfg, nnx.Rngs(d2l.get_key()))
    return model, nnx.Optimizer(model, optax.adam(cfg.lr), wrt=nnx.Param)

def checkpoint_tree(model, optimizer, key, step, cfg):
    return {'model': nnx.to_pure_dict(nnx.state(model)),
            'optimizer': nnx.to_pure_dict(nnx.state(optimizer)),
            'rng': key, 'step': step, 'cfg': asdict(cfg)}

cfg = Config()
data = jax.random.normal(d2l.get_key(), (256, cfg.num_inputs))
target = (data @ jax.random.normal(d2l.get_key(), (cfg.num_inputs, 1))
          + 0.1 * jax.random.normal(d2l.get_key(), (256, 1)))

def loss(model, X, y):
    return jnp.mean((model(X) - y) ** 2)

@nnx.jit
def step(model, optimizer, idx):
    l, grads = nnx.value_and_grad(loss)(model, data[idx], target[idx])
    optimizer.update(model, grads)
    return l

def train(model, optimizer, key, num_steps):
    losses = []
    for _ in range(num_steps):
        key, subkey = jax.random.split(key)
        idx = jax.random.randint(subkey, (cfg.batch_size,), 0, len(data))
        losses.append(step(model, optimizer, idx))
    return key, [float(l) for l in losses]

net, opt = fresh_state(cfg)
key = jax.random.key(0)                     # draws the minibatches
key, _ = train(net, opt, key, 200)
path = os.path.abspath('run-jax')           # orbax wants an absolute path
ckptr = ocp.StandardCheckpointer()
ckptr.save(path, checkpoint_tree(net, opt, key, 200, cfg), force=True)
ckptr.wait_until_finished()
key, uninterrupted = train(net, opt, key, 5)
```

现在模拟在一个新进程中重启：`resume` 从保存的配置重建模型与优化器，可选地连同权重一起恢复优化器与 RNG 状态，并跑完至 `num_steps` 的剩余步数；`max_diff` 报告两个模型间最大的逐元素权重差异：

:begin_tab:`tensorflow`
由于 Keras 的 `Adam` 在首次更新时才惰性创建其动量变量，`resume` 在向优化器恢复之前先调用 `opt.build(model.trainable_variables)`。
:end_tab:
```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab mxnet
def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    with open(path + '.json') as f:
        cfg = Config(**json.load(f)['cfg'])  # the config travels with the run
    model = build(cfg)
    trainer = gluon.Trainer(model.collect_params(), 'adam',
                            {'learning_rate': cfg.lr})
    rng = np.random.default_rng(0)           # seeded as at the start
    meta = load_checkpoint(path, model,
                           trainer if restore_optimizer else None,
                           rng=rng if restore_rng else None)
    return model, train(model, trainer, rng, num_steps - meta['step'])

def max_diff(a, b):
    return max(float(mnp.abs(p.data() - q.data()).max()) for p, q in
               zip(a.collect_params().values(), b.collect_params().values()))
```

```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab pytorch
def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    cfg = Config(**torch.load(path, weights_only=True)['cfg'])  # saved config
    model = build(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rng = torch.Generator().manual_seed(0)  # seeded as at the start
    ckpt = load_checkpoint(path, model, opt if restore_optimizer else None,
                           rng=rng if restore_rng else None)
    return model, train(model, opt, rng, num_steps - ckpt['step'])

def max_diff(a, b):
    return max((p - q).abs().max().item()
               for p, q in zip(a.parameters(), b.parameters()))
```

```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab tensorflow
def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    with open(path + '.cfg.json') as f:
        cfg = Config(**json.load(f))
    model, opt = build(cfg), tf.keras.optimizers.Adam(cfg.lr)
    rng = tf.random.Generator.from_seed(0)  # seeded as at the start
    step = tf.Variable(0)
    parts = {'model': model, 'step': step}
    if restore_optimizer:
        opt.build(model.trainable_variables)  # create Adam's variables first
        parts['optimizer'] = opt
    if restore_rng:
        parts['rng'] = rng
    status = tf.train.Checkpoint(**parts).restore(path)
    status.assert_existing_objects_matched().expect_partial()
    return model, train(model, opt, rng, num_steps - int(step))

def max_diff(a, b):
    return max(float(tf.reduce_max(tf.abs(p - q)))
               for p, q in zip(a.weights, b.weights))
```

```{.python .input #saving-loading-checkpointing-a-training-run-3}
%%tab jax
def load_into(obj, saved):
    state = nnx.state(obj)
    nnx.replace_by_pure_dict(state, saved)
    nnx.update(obj, state)

def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    ckpt = ckptr.restore(path)              # the saved tree, as it is
    model, opt = fresh_state(Config(**ckpt['cfg']))
    load_into(model, ckpt['model'])
    if restore_optimizer:
        load_into(opt, ckpt['optimizer'])
    key = jax.random.key(0)                 # seeded as at the start
    if restore_rng:
        key = ckpt['rng']
    _, losses = train(model, opt, key, num_steps - ckpt['step'])
    return model, losses

def max_diff(a, b):
    return max(float(jnp.abs(p - q).max()) for p, q in
               zip(jax.tree.leaves(nnx.state(a)), jax.tree.leaves(nnx.state(b))))
```

我们把恢复完整检查点与只省略随机生成器（`restore_rng=False`，仿佛脚本只是从 `0` 重新播种）作对比，并对不间断的 205 步 `net` 度量最大权重差异：

```{.python .input #saving-loading-checkpointing-a-training-run-5}
for name, kwargs in (('full checkpoint', {}),
                     ('without the generator', {'restore_rng': False})):
    resumed, _ = resume(path, 205, **kwargs)
    print(f'{name:22s} max |difference| {max_diff(resumed, net):.3g}')
```

恢复完整检查点以零误差（逐位）复现了不间断的权重。省略 RNG 状态会让恢复的循环重放最初的小批量而非抽取后续的，引入约 0.004 到 0.02 的权重差异（注意，逐位相等还假设运算确定性，:numref:`sec_repro` 将考察这一点）。

丢掉*优化器*状态的破坏性大得多。下面我们在保存的权重与 RNG 状态完好、但 Adam 优化器全新构建的情况下恢复，并排比较恢复后的五个小批量损失：

```{.python .input #saving-loading-checkpointing-a-training-run-4}
_, full = resume(path, 205)
_, fresh = resume(path, 205, restore_optimizer=False)
print('saved optimizer:', [round(l, 4) for l in full])
print('fresh optimizer:', [round(l, 4) for l in fresh])
```

带保存的优化器状态，训练平滑接续，损失徘徊在 0.01 或更低。换成全新的 Adam 优化器，*一步*就把损失吹大约一千倍，四步之后仍高出百倍以上。

为什么全新 Adam 的一步会摧毁一个几乎收敛的模型？:eqref:`eq_saving_adam` 把整件事讲清了。从 $\mathbf{m} = \mathbf{0}$ 与 $\mathbf{v} = \mathbf{0}$ 出发，Adam 在第 1 步的偏差修正恰好除尽初始化因子，留下 $\hat{\mathbf{m}} = \mathbf{g}$ 与 $\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$。于是任何梯度非零的参数都走出 $\eta\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$：整整一个学习率，不管它的梯度多小。相比之下，保存的 $\mathbf{v}$ 记得训练早期大得多的平方梯度，使 $\sqrt{\hat{\mathbf{v}}}$ 相对微小的后期梯度仍然很大，更新保持温和。模型越接近收敛，未初始化的 Adam 重启就越猛烈。只有权重永远不足以恢复训练。

## 预训练权重

现在转向保存状态的第二个主要用途：用别人训练好的权重做初始化。在 ImageNet（1,000 类、120 万图像）上训练的骨干网络学到了能干净迁移到新任务的丰富视觉表示。把它适配到 10 类问题很简单：加载除最终分类器*头*外的每一层，并换上一个全新的 10 输出线性层。下面以 ResNet-50（约 2500 万参数，去掉 1,000 类的头后为 2350 万）演示。我们将在 :numref:`chap_cnn` 与 :numref:`chap_modern_cnn` 中研究卷积网络；就权重加载而言，ResNet-50 不过是一份几百个命名张量的状态字典。

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab mxnet
net = gluon.model_zoo.vision.resnet50_v1(pretrained=True)  # ~100 MB once
net.output = nn.Dense(10, in_units=2048)          # new 10-class head
net.output.initialize()
net.output
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab pytorch
net = resnet50(weights=ResNet50_Weights.DEFAULT)  # ~100 MB once
net.fc = nn.Linear(net.fc.in_features, 10)        # new 10-class head
net.fc
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab tensorflow
backbone = tf.keras.applications.ResNet50(        # ~95 MB once
    weights='imagenet', include_top=False, pooling='avg')
net = tf.keras.Sequential([backbone, tf.keras.layers.Dense(10, name='head')])
net(tf.zeros((1, 224, 224, 3)))                   # create the new head
net.layers[-1].kernel.shape
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-1}
%%tab jax
net = ResNet50.from_pretrained()                  # ~100 MB once
net.fc = nnx.Linear(2048, 10, rngs=nnx.Rngs(d2l.get_key()))  # new head
net.fc.kernel.shape
```

外部权重文件很少与自定义目标模型一一对应，而静默忽略不匹配是出名的 bug 来源。为看清细心的加载器如何审计部分迁移，我们从预训练 ResNet-50 的状态里剥离两组张量：分类头（我们*有意*替换的）与骨干的整个最后阶段（模拟损坏或不匹配的检查点）。把剩余张量加载进新建的 10 类 ResNet-50，可以检视两个诊断集合：*缺失*键（文件中没有的模型参数，保持随机初始化）与*意外*键（模型用不上的文件条目）。

:begin_tab:`pytorch`
`load_state_dict(..., strict=False)` 加载匹配的键，并直接返回 `(missing_keys, unexpected_keys)`：
:end_tab:

:begin_tab:`mxnet, tensorflow, jax`
我们把缺失与意外键计算为模型参数路径与检查点键之间的集合差：
:end_tab:
```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab mxnet
damaged = {name: p.data() for name, p in net.collect_params().items()
           if not name.startswith(('output', 'features.7'))}
target = gluon.model_zoo.vision.resnet50_v1(classes=10)
target.initialize()
target.load_dict(damaged, allow_missing=True, ignore_extra=True)  # silent
names = set(target.collect_params())
print('missing by block:', dict(Counter(
    '.'.join(k.split('.')[:2]) if k.startswith('features') else k.split('.')[0]
    for k in sorted(names - set(damaged)))))
print('unexpected:', sorted(set(damaged) - names))
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab pytorch
damaged = {k: v for k, v in net.state_dict().items()
           if not k.startswith(('fc.', 'layer4.'))}
target = resnet50(weights=None)
target.fc = nn.Linear(target.fc.in_features, 10)
report = target.load_state_dict(damaged, strict=False)
print('missing by block:', dict(Counter(
    k.split('.')[0] for k in report.missing_keys)))
print('unexpected:', report.unexpected_keys)
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab tensorflow
damaged = {v.path: v for v in backbone.weights
           if not v.path.startswith('conv5_')}
target = tf.keras.Sequential([
    tf.keras.applications.ResNet50(weights=None, include_top=False,
                                   pooling='avg'),
    tf.keras.layers.Dense(10, name='head')])
target(tf.zeros((1, 224, 224, 3)))
for v in target.weights:
    if v.path in damaged:
        v.assign(damaged[v.path])         # raises if the shapes differ
paths = {v.path for v in target.weights}
print('missing by block:', dict(Counter(
    p.split('/')[-2].split('_')[0] for p in sorted(paths - set(damaged)))))
print('unexpected:', sorted(set(damaged) - paths))
```

```{.python .input #saving-loading-loading-weights-you-did-not-train-2}
%%tab jax
def flat_state(model):
    return traverse_util.flatten_dict(nnx.to_pure_dict(nnx.state(model)))

damaged = {path: v for path, v in flat_state(net).items()
           if path[0] != 'fc' and path[:2] != ('stages', 3)}
target = ResNet50(num_classes=10, rngs=nnx.Rngs(d2l.get_key()))
fresh = flat_state(target)
state = nnx.state(target)
nnx.replace_by_pure_dict(state, traverse_util.unflatten_dict(
    {**fresh, **{p: v for p, v in damaged.items() if p in fresh}}))
nnx.update(target, state)
print('missing by block:', dict(Counter(
    f'stages.{p[1]}' if p[0] == 'stages' else p[0]
    for p in sorted(set(fresh) - set(damaged)))))
print('unexpected:', sorted(set(damaged) - set(fresh)))
```

新的 10 类头的权重与偏置出现在缺失键里是预期内的，因为那个头从随机初始化起步。来自骨干最后阶段的缺失键则是危险信号：若我们盲目地做部分匹配加载，这个“预训练” ResNet-50 的一大块会静默保持随机噪声。此处意外集合为空；非空的意外集合通常意味着某个模块被改名、其权重从未被加载。生产代码中，务必显式断言缺失与意外集合*只*包含你打算替换或丢弃的层，对其他任何东西抛出错误。

验证之后，迁移学习通常先*冻结*预训练骨干（:numref:`subsec_freezing`），使最初的更新只训练新头，再选择性地解冻更深的层（:numref:`sec_fine_tuning`）。

本章到目前为止的一切都住在主机 CPU 内存里。:numref:`sec_use_gpu` 中，我们把状态与计算一起搬到 GPU 上。

## 小结

持久化一个模型保存的是它的*状态*（一个把模块树路径映射到参数与缓冲张量的字典），而架构本身活在代码里。由于 Python 的 `pickle` 会在加载时执行任意代码，跨信任边界分享的权重应使用 `safetensors` 这类无代码格式（8 字节长度前缀、JSON 头、打包的张量字节）。崩溃安全的训练检查点经临时文件原子写入，并捕获五个组件：模型状态、优化器状态、RNG 状态、步计数器与配置。恢复全部五者可逐位续训；丢掉 RNG 状态会让数据流漂移，丢掉 Adam 的动量则让恢复后的第一步以完整学习率移动每个参数、损失飙升几个数量级。向修改后的架构加载预训练权重时，始终对照预期审计缺失与意外键集合，而不是静默忽略不匹配。

## 练习

1. [code] **safetensors 头部。** MLP 的 safetensors 文件的头部长度是文件开头的 8 字节小端整数（:numref:`fig_bg_safetensors_layout`）。
    1. 预测并实测：隐藏宽度翻倍、以及增加第三层时，该长度如何变化。解释头部的哪些部分才依赖张量大小。
    1. 只用头部与文件 seek、不用 safetensors 库，从文件读出隐藏层的偏置。以头部记录的 dtype 与形状解码字节，并验证结果等于 `load_file` 返回的张量。
    1. 解释为什么基于 pickle 的检查点不反序列化整个对象图就无法提供同样的单张量读取。

:begin_tab:`mxnet`
2. [code] **部分加载。** 定义 `MLP2`：`MLP` 的副本，在输出层前插入宽 256 的第二个隐藏层 `hidden2`，并把属性 `output` 改名为 `head`。
    1. 以 `load_dict(..., allow_missing=True, ignore_extra=True)` 把 `mlp.safetensors` 载入 `MLP2`。计算缺失与意外键集合，并解释每一项。
    1. 加载前把文件中的键改名为 `MLP2` 所用的名字。确认只有 `hidden2` 保持全新初始化，并让加载在出现任何意外键、以及 `hidden2` 之外的任何缺失键时报错。

    *改编自 Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“Warmstarting Model Using Parameters from a Different Model”。*
:end_tab:

:begin_tab:`pytorch`
2. [code] **部分加载。** 定义 `MLP2`：`MLP` 的副本，在输出层前插入宽 256 的第二个隐藏层 `hidden2`，并把属性 `output` 改名为 `head`。
    1. 以 `load_state_dict(..., strict=False)` 把 `mlp.safetensors` 载入 `MLP2`。阅读返回的报告，解释每个缺失键与意外键。
    1. 加载前把文件中的键改名为 `MLP2` 所用的名字。确认只有 `hidden2` 保持全新初始化，并让加载在出现任何意外键、以及 `hidden2` 之外的任何缺失键时报错。

    *改编自 Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“Warmstarting Model Using Parameters from a Different Model”。*
:end_tab:

:begin_tab:`tensorflow`
2. [code] **部分加载。** 定义 `MLP2`：`MLP` 的副本，在输出层前插入宽 256、名为 `hidden2` 的第二个隐藏层，并把输出层命名为 `head` 而非 `output`。
    1. 通过给每个 `path` 出现在文件中的变量赋值，把 `mlp.safetensors` 载入 `MLP2`。列出保持全新初始化的变量与找不到变量的文件条目，并逐一解释。
    1. 赋值前把文件中的键改名为 `MLP2` 所用的路径。确认只有 `hidden2` 保持全新初始化，并让加载在出现任何意外键、以及 `hidden2` 之外的任何缺失路径时报错。

    *改编自 Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“Warmstarting Model Using Parameters from a Different Model”。*
:end_tab:

:begin_tab:`jax`
2. [code] **部分加载。** 定义 `MLP2`：`MLP` 的副本，在输出层前插入宽 256 的第二个隐藏层 `hidden2`，并把属性 `output` 改名为 `head`。
    1. 用类似加载损坏 ResNet-50 状态的键集合合并，把 `mlp.safetensors` 载入 `MLP2`。报告缺失与意外键集合，并解释每一项。
    1. 合并前把文件中的键改名为 `MLP2` 所用的名字。确认只有 `hidden2` 保持全新初始化，并让合并在出现任何意外键、以及 `hidden2` 之外的任何缺失键时报错。

    *改编自 Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，“Warmstarting Model Using Parameters from a Different Model”。*
:end_tab:

3. [code] **Dtype 往返。** ● `float16` 存 5 个指数位与 10 个尾数位，而 `float32` 为 8 与 23（:numref:`sec_numerics`）。把一个 `MLP` 的参数转成 `float16`、保存，再载回一个 `float32` 的 `MLP`。
    1. 从尾数宽度预测被恢复参数的最大相对误差。测量恢复值与原值之间的最大绝对差，以及在非零参数上的最大相对差。解释任何相对误差超过预测的参数。
    1. 在 `X` 上比较原 `MLP` 与恢复后 `MLP` 的输出，判断该往返用于推理是否可接受。
    1. Adam 保存平方梯度的滚动平均。计算 `float16` 会为 $10^{-4}$ 的梯度条目的平方存下什么，并解释为什么可恢复的检查点要以 `float32` 保存优化器状态。

4. [extended] **崩溃安全的清单。** ●
    1. 构建一个工具：在全新的、按步数编号的前缀下写模型状态、优化器状态与一个 JSON 元数据文件，然后通过把一份记录每个文件名字、大小与校验和的清单重命名到位来发布三者。
    1. 模拟两种故障：三个文件写完之后、清单重命名之前崩溃；以及已发布检查点的一个文件被截断。展示重载在第一种情况下从上一个完整检查点恢复、在第二种情况下拒绝损坏的检查点。
    1. 重命名是原子的，因此读者看到的要么是旧清单要么是新清单。POSIX 并不要求被重命名文件的数据在重命名之前到达磁盘。`os.fsync` 把一个文件、或一个目录条目的缓冲写入强制落盘。指出该工具必须在何处调用 `os.fsync` 才能让断电后旧检查点或新检查点二者完好，并解释每次调用。

[Discussions](https://d2l.discourse.group/t/36757)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.6]{.kicker}

文件 I/O、检查点与序列化<br>**状态字典 · pickle RCE vs. safetensors · 5 部分原子检查点 · 预训练键审计**
:::
:::

::: {.slide title="为什么检查点与安全文件事关重大"}
[容错与安全]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬件故障是日常：** 在 $16{,}384$ 块 GPU 上预训练 Llama 3 405B 的 54 天里，Meta 记录了 **419 次意外中断**（约每 3 小时崩溃一次）。
- **恢复需要的不只是权重：** 只凭保存的权重重启 Adam，第一次更新步就会把损失吹大 $>100\times$。
- **加载即执行任意代码：** 下载第三方 `pickle` 检查点，调用 `load` 的一刻就可能执行恶意 shell 命令。
:::

::: {.col .fig .big}
@fig:ch05-bg-io-three-stakes
:::
:::
:::

::: {.slide title="我们序列化状态树，从不序列化 Python 类代码"}
[状态 vs. 架构]{.kicker}

::: {.cols .vc}
::: {.col}
- 状态字典只存 `(path, shape, dtype, raw_bytes)`，找不到 `MLP` 类的任何痕迹：

@saving-loading-state-not-code-2
:::

::: {.col .fig}
@fig:ch05-bg-state-not-code
:::
:::
:::

::: {.slide title="安全隐患：Python pickle 加载即执行代码"}
[为什么 pickle 不适合分享]{.kicker}

::: {.cols .vc}
::: {.col}
- Python 的 `pickle` 格式是一台基于栈的虚拟机，执行 `__reduce__` 返回的任意可调用对象：

@saving-loading-code-execution-on-load-1

@saving-loading-safetensors-the-interchange-format-1
:::

::: {.col .fig}
@fig:ch05-bg-pickle-rce-vs-safe
:::
:::
:::

::: {.slide title="硬化的加载器默认拒绝任意对象"}
[白名单式反序列化器]{.kicker}

::: {.cols .vc}
::: {.col}
- 硬化的加载器拒绝任意 pickle 对象，而 `safetensors` 从根本上消除了操作码解析器的攻击面：

@saving-loading-safetensors-the-interchange-format-2
:::

::: {.col .fig}
@fig:ch05-bg-pickle-rce-vs-safe
:::
:::
:::

::: {.slide title="safetensors 格式：零代码、零拷贝 mmap"}
[安全的权重交换]{.kicker}

`safetensors` 文件在三个扁平段中保存被动元数据与原始张量字节：

![](../img/bg-safetensors-layout.svg){.nostretch width=85%}

1. **8 字节无符号小端整数（`<Q`）：** JSON 头的精确字节长度 $n$。
2. **UTF-8 JSON 头（$n$ 字节）：** 把每个张量的路径名映射到其 `dtype`、`shape` 与相对数据段的 `[begin, end]` 字节偏移。
3. **打包的原始张量字节：** 背靠背对齐的连续数组缓冲，支持瞬时**零拷贝内存映射（`mmap`）**与单张量随机访问，无需读取整个文件。
:::

::: {.slide title="逐字节保存并审计 safetensors 文件"}
[safetensors 往返与头部检视]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们把 MLP 保存到 `mlp.safetensors`、验证逐位恢复，并用标准 `struct` 与 `json` 解析其头部。
:::

::: {.col .fig}
@fig:ch05-bg-safetensors-audit
:::
:::
:::

::: {.slide title="保存与恢复 safetensors 文件"}
[safetensors 往返与头部检视]{.kicker}

@-saving-loading-safetensors-the-interchange-format-3
:::

::: {.slide title="手工解析 safetensors 头部"}
[safetensors 往返与头部检视]{.kicker}

@saving-loading-safetensors-the-interchange-format-4
:::

::: {.slide title="为什么恢复训练需要优化器状态"}
[有状态的 Adam 优化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} \leftarrow \mathbf{w} - \eta \, \frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}} + \epsilon}$$

- **全新 Adam 为何让损失飙升：** 恢复时丢掉 $\mathbf{m}$ 与 $\mathbf{v}$（$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$）迫使第 1 步的偏差修正给出 $\hat{\mathbf{m}}_1 = \mathbf{g}$ 与 $\hat{\mathbf{v}}_1 = \mathbf{g} \odot \mathbf{g}$。
- **整步冲击：** 每个参数走出 $\Delta w_i = -\eta \, \frac{g_i}{|g_i| + \epsilon} \approx \pm \eta$，跃出收敛盆地。
:::

::: {.col .fig}
@fig:ch05-bg-fresh-adam-shock
:::
:::
:::

::: {.slide title="可恢复训练检查点的五个隔间"}
[完整的检查点解剖]{.kicker}

::: {.cols .vc}
::: {.col}
- **五个必需的状态：** 模型状态（参数 + 缓冲）、优化器状态（$\mathbf{m}, \mathbf{v}$）、PRNG 状态（CPU、GPU、数据加载器）、步计数器 $t$ 与架构配置。
- **崩溃安全的原子写入：** 始终写入临时文件（`path + '.tmp'`）并调用 `os.replace(tmp, path)`，使写入中途的崩溃绝不损坏上一个检查点。
:::

::: {.col .fig .big}
![](../img/bg-checkpoint-contents.svg){.nostretch width=90%}
:::
:::
:::

::: {.slide title="估算 8B 参数检查点：磁盘上的 96 GB"}
[检查点存储算术]{.kicker}

::: {.cols .vc}
::: {.col}
- **推理文件（`bf16` 下 `16 GB`）：** 只存 $2\text{ B/参数}$ 的模型权重 $\mathbf{w}$。
- **可恢复训练检查点（`fp32` 下 `96 GB`）：** 存权重 $\mathbf{w}$（`32 GB`）$+$ Adam $\mathbf{m}$（`32 GB`）$+$ Adam $\mathbf{v}$（`32 GB`）$= 12\text{ B/参数}$（为推理的 $6\times$；梯度 $\mathbf{g}$ 不落盘）。
:::

::: {.col .fig .big}
@fig:ch05-bg-checkpoint-96gb-budget
:::
:::
:::

::: {.slide title="实现原子的保存与加载辅助函数" only="pytorch,mxnet"}
[代码中的崩溃安全检查点]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们的 `save_checkpoint` 辅助函数打包全部五个隔间，并经 `os.replace` 原子提交。
:::

::: {.col .fig}
@fig:ch05-bg-atomic-write-replace
:::
:::
:::

::: {.slide title="代码中的原子保存与加载辅助函数" only="pytorch,mxnet"}
[代码中的崩溃安全检查点]{.kicker}

@-saving-loading-checkpointing-a-training-run-1
:::

::: {.slide title="200 步之后测试逐位恢复"}
[实验验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 恢复全部五个隔间逐位复现第 201–205 步（差异 `0.0`），而省略 RNG 状态会重放早期小批量：

@saving-loading-checkpointing-a-training-run-5
:::

::: {.col .fig}
@fig:ch05-bg-bitwise-resume-test
:::
:::
:::

::: {.slide title="丢掉优化器状态摧毁接近收敛的模型"}
[全新 Adam 的损失飙升]{.kicker}

::: {.cols .vc}
::: {.col}
- 从第 200 步恢复，权重与 RNG 状态俱在——但 Adam 优化器**全新初始化**——损失在第一次更新后跳升约三个数量级：

@saving-loading-checkpointing-a-training-run-4
:::

::: {.col .fig}
@fig:ch05-bg-fresh-adam-shock
:::
:::
:::

::: {.slide title="在新头之下加载预训练骨干权重"}
[迁移学习设置]{.kicker}

把 ImageNet 预训练的 ResNet-50（约 $25\text{M}$ 参数、$1{,}000$ 类）适配到 10 类数据集时，我们保留预训练骨干、替换最终的线性头（`2048 -> 10`）：

@saving-loading-loading-weights-you-did-not-train-1
:::

::: {.slide title="部分加载时审计缺失与意外键"}
[抓住静默的检查点不匹配]{.kicker}

::: {.cols .vc}
::: {.col}
- 把外部权重非严格地加载进修改后的架构时，始终检查缺失与意外键。
:::

::: {.col .fig}
@fig:ch05-bg-transfer-key-audit
:::
:::
:::

::: {.slide title="解读部分加载的键审计"}
[抓住静默的检查点不匹配]{.kicker}

@saving-loading-loading-weights-you-did-not-train-2
:::

::: {.slide title="概念自查：序列化与检查点恢复"}
[概念自查]{.kicker}

算出这三道检查点问题：

1. 假设保存到 `mlp.safetensors` 的 MLP（$20 \to 256 \to 10$，`float32`）的 JSON 头为 $n = 296$ 字节（精确长度取决于框架写入的张量名）。文件的精确总字节数是多少？
2. 我们的 $20 \to 64 \to 1$ 回归器有 $20 \times 64 + 64 + 64 \times 1 + 1 = 1{,}409$ 个参数。若以全新 Adam（$\mathbf{m}=\mathbf{v}=\mathbf{0}$）在 $\eta = 0.05$ 下恢复，且每个梯度条目都非零，第一次参数更新的欧几里得范数 $\|\Delta \mathbf{w}\|_2$ 是多少？
3. 你把 ResNet-50 的 `self.fc` 改名为 `self.classifier`，并以 `strict=False` 加载原始预训练检查点。`missing_keys` 与 `unexpected_keys` 中各有什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$8 + 296 + 4 \times 7{,}946 = 32{,}088$ 字节：** 8 字节长度前缀 $+$ 296 字节 JSON 头 $+$ $7{,}946$ 个 `float32` 参数的 $31{,}784$ 字节。
2. **$\|\Delta \mathbf{w}\|_2 \approx 0.05 \sqrt{1{,}409} \approx 1.88$：** 每个坐标走出 $\pm \eta = \pm 0.05$，不管 $\|\mathbf{g}\|_2$ 多小。
3. **`missing_keys` 列出 `classifier.weight, classifier.bias`（保持随机）；`unexpected_keys` 列出 `fc.weight, fc.bias`（文件中被忽略）。**
:::
:::

::: {.slide title="小结：保存、加载与预训练权重"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **状态字典与 `safetensors`：** 按树路径为键保存张量数据；跨信任边界用 `safetensors`（8 字节长度 + JSON + 原始字节）实现零 RCE、零拷贝 `mmap` 的分享。
- **5 部分原子检查点：** 经 `.tmp` + `os.replace` 保存模型状态、优化器 $\mathbf{m}, \mathbf{v}$、PRNG 状态、步数 $t$ 与配置（8B 模型为 $12\text{ B/参数} = 96\text{ GB}$）。
- **预训练键审计：** 断言 `missing_keys` 与 `unexpected_keys` *只*包含有意替换的层。
:::

::: {.col .fig .big}
@fig:ch05-bg-io-summary
:::
:::
:::
