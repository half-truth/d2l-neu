```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 可复现性与检视
:label:`sec_repro`

假设你在训练脚本里改了一行，Fashion-MNIST 上的验证准确率上升了 0.3 个百分点。庆祝之前，你需要知道*未改动*的脚本两次运行自身会有多大波动。:numref:`subsec_seed_spread` 中我们把 softmax 回归跑五次、唯一区别是随机种子，看到最终准确率仅因不同的初始权重与批次洗牌就相差一到四个百分点，把 0.3 点的增益完全淹没。

调试崩溃的训练运行则是镜像问题：如果损失在数小时训练后爆炸成 NaN，我们希望复现崩溃之前的确切步骤序列，然后探入运行中的网络、锁定哪一层发出了第一个非有限值。

本节把两半一起解决。首先，通过控制伪随机数生成器——全局种子、私有生成器对象、多工作进程数据加载器——让运行可重复；然后处理更棘手的 GPU 皱纹：并行原子归约下的浮点非结合性。其次，我们用*钩子*（及其各框架的等价物）在不修改代码的情况下检视运行中的模型：记录激活尺度、捕获第一个 NaN 层、监控梯度范数。两半相互印证：只有当两次运行之间再无其他变化时，内部诊断才能在两个代码版本间比较。第一遍阅读时，可以快览生成器对象与数据加载器工作进程两小节，等你的数据管线开始做随机增广之后再回头细读。

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection-1}
%%tab mxnet, tensorflow
import random
```

```{.python .input #reproducibility-inspection-reproducibility-and-inspection-1}
%%tab pytorch
from torch.utils.data import DataLoader, Dataset
```

## 种子与随机数生成器
:label:`subsec_seeds_randomness`

随机性潜入训练管线的地方远比多数实践者意识到的多：权重初始化（:numref:`sec_init_param`）、每一步的 dropout 掩码、逐 epoch 的小批量洗牌、随机数据增广（裁剪、翻转、颜色抖动）、以及并行的数据加载器工作进程。每个随机数都来自一个*伪随机数生成器*（PRNG）——确定性算法，其整个序列由初始*种子*决定。因此给管线触碰的每个生成器播种，就能锁死每一次随机抽取。

### 全局种子

深度学习框架要么从共享的全局生成器抽取随机数，要么要求显式传入生成器状态。下面在一个五步的小训练循环上演示播种，其中权重与合成输入全部来自同一个种子源。

:begin_tab:`mxnet`
`mnp.random.seed(k)` 播种框架的全局 CPU 与 GPU 生成器（注意：若用到 Python 的 `random` 与 NumPy 的 `np.random`，须单独播种）。
:end_tab:

:begin_tab:`pytorch`
`torch.manual_seed(k)` 播种框架的全局 CPU 与 GPU 生成器（注意：若用到 Python 的 `random` 与 NumPy 的 `np.random`，须单独播种）。
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.utils.set_random_seed(k)` 一次调用播种 Python 的 `random`、NumPy 的全局 RNG 与 TensorFlow 的全局 RNG。
:end_tab:

:begin_tab:`jax`
JAX 没有全局 RNG：每个随机函数都接收显式的*键*（`jax.random.key(seed)`），经 `jax.random.split` 派生独立的流。
:end_tab:
```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab mxnet
def train_once(seed):
    mnp.random.seed(seed)  # seeds the generator on every device
    net = nn.Sequential()
    net.add(nn.Dense(32, activation='relu'), nn.Dense(1))
    net.initialize()
    trainer = gluon.Trainer(net.collect_params(),
                            'sgd', {'learning_rate': 0.1})
    X = mnp.random.normal(0, 1, (128, 20))
    y = mnp.random.normal(0, 1, (128, 1))
    for _ in range(5):
        with autograd.record():
            loss = ((net(X) - y) ** 2).mean()
        loss.backward()
        trainer.step(1)  # the loss is already a mean
    return loss.item(), net[0].weight.data().copy()

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      loss_a == loss_b, bool((w_a == w_b).all()))
print('different seed:', loss_a, 'vs', loss_c)
```

```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab pytorch
def train_once(seed):
    torch.manual_seed(seed)  # seeds the CPU and every GPU
    net = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    X, y = torch.randn(128, 20), torch.randn(128, 1)
    for _ in range(5):
        opt.zero_grad()
        loss = ((net(X) - y) ** 2).mean()
        loss.backward()
        opt.step()
    return loss.item(), net[0].weight.detach().clone()

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      loss_a == loss_b, torch.equal(w_a, w_b))
print('different seed:', loss_a, 'vs', loss_c)
```

```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab tensorflow
def train_once(seed):
    tf.keras.utils.set_random_seed(seed)  # seeds Python, NumPy, and TF
    with tf.device('/CPU:0'):  # see Deterministic Arithmetic below
        net = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(1)])
        opt = tf.keras.optimizers.SGD(learning_rate=0.1)
        X, y = tf.random.normal((128, 20)), tf.random.normal((128, 1))
        for _ in range(5):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((net(X) - y) ** 2)
            grads = tape.gradient(loss, net.trainable_variables)
            opt.apply_gradients(zip(grads, net.trainable_variables))
        return float(loss), tf.identity(net.layers[0].kernel)

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      loss_a == loss_b, bool(tf.reduce_all(w_a == w_b)))
print('different seed:', loss_a, 'vs', loss_c)
```

```{.python .input #reproducibility-inspection-seeds-and-randomness}
%%tab jax
def train_once(seed):
    key_init, key_X, key_y = jax.random.split(jax.random.key(seed), 3)
    rngs = nnx.Rngs(key_init)
    net = nnx.Sequential(nnx.Linear(20, 32, rngs=rngs),
                         nnx.relu,
                         nnx.Linear(32, 1, rngs=rngs))
    X = jax.random.normal(key_X, (128, 20))
    y = jax.random.normal(key_y, (128, 1))
    optimizer = nnx.Optimizer(net, optax.sgd(0.1), wrt=nnx.Param)
    loss_fn = lambda model: ((model(X) - y) ** 2).mean()
    for _ in range(5):
        loss, grads = nnx.value_and_grad(loss_fn)(net)
        optimizer.update(net, grads)
    return loss, net.layers[0].kernel[...]

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      bool(loss_a == loss_b), bool(jnp.array_equal(w_a, w_b)))
print('different seed:', loss_a, 'vs', loss_c)
```

两次 `seed=0` 的运行*逐位*一致（每个权重与最终损失都相同），因为相同的初始权重、数据与确定性算术产生相同的梯度（运算次序在 :numref:`subsec_deterministic_arithmetic` 中考察）。把种子换成 `1` 则得到不同的轨迹与损失。

:begin_tab:`tensorflow`
我们把 TensorFlow 的运行放在了 CPU 上。在 GPU 上，同样的种子代码给出相等的损失，但某些运行中权重的最低几位会不同。
:end_tab:

### 生成器对象

依赖单一全局 PRNG 会把每个从中抽取的代码耦合起来：调试时多加一层、或临时加一个随机打印，就会平移整条下游流，同时悄悄改变训练/验证切分、权重初始化与 dropout 掩码。私有的*生成器对象*把自己的流隔离在独立的种子之后，别处不相关的抽取永远扰动不了它。

:begin_tab:`mxnet`
由于 MXNet 没有私有生成器对象，我们在必须保持固定的抽取之前重新播种：
:end_tab:

:begin_tab:`pytorch`
`torch.Generator().manual_seed(42)` 创建一条不受全局抽取影响的隔离 PRNG 流：
:end_tab:

:begin_tab:`tensorflow`
`tf.random.Generator.from_seed(42)` 创建一条不受全局抽取影响的隔离 PRNG 流：
:end_tab:

:begin_tab:`jax`
每个 JAX 键本就是无状态的隔离值——用 `key_other` 抽取从不影响 `key_split`：
:end_tab:
```{.python .input #reproducibility-inspection-generator-objects}
%%tab mxnet
mnp.random.seed(42)
split = mnp.arange(10)
mnp.random.shuffle(split)  # mnp has no permutation; shuffle in place
_ = mnp.random.normal(0, 1, (1000,))  # unrelated draws from the same stream
mnp.random.seed(42)  # seed again where the draws must stay fixed
split_again = mnp.arange(10)
mnp.random.shuffle(split_again)
print(bool((split == split_again).all()), split)
```

```{.python .input #reproducibility-inspection-generator-objects}
%%tab pytorch
g = torch.Generator().manual_seed(42)
split = torch.randperm(10, generator=g)
_ = torch.randn(1000)  # unrelated draws from the global generator
split_again = torch.randperm(10, generator=g.manual_seed(42))
print(torch.equal(split, split_again), split)
```

```{.python .input #reproducibility-inspection-generator-objects}
%%tab tensorflow
g = tf.random.Generator.from_seed(42)
split = tf.argsort(g.uniform((10,)))  # a random permutation from g's stream
_ = tf.random.normal((1000,))  # unrelated draws from the global generator
split_again = tf.argsort(tf.random.Generator.from_seed(42).uniform((10,)))
print(bool(tf.reduce_all(split == split_again)), split.numpy())
```

```{.python .input #reproducibility-inspection-generator-objects}
%%tab jax
key_split, key_other = jax.random.split(jax.random.key(42))
split = jax.random.permutation(key_split, 10)
_ = jax.random.normal(key_other, (1000,))  # unrelated draws, their own key
split_again = jax.random.permutation(key_split, 10)
print(bool(jnp.array_equal(split, split_again)), split)
```

### 数据加载器工作进程

当数据加载器在并行的*工作进程*中准备小批量时，随机数据增广引入两种静默失效。若工作进程经操作系统 `fork` 以主进程克隆体的方式产生而未重新播种，每个工作进程继承完全相同的生成器状态、生成相同的“随机”增广。反之，若每个工作进程从操作系统熵初始化，则任何两次运行都不可能匹配。

:begin_tab:`mxnet`
Gluon 的 `DataLoader` 以 NumPy 全局 RNG 状态的相同副本 fork 工作进程，且不接受 `worker_init_fn`。为避免各工作进程抽取相同，在 `__getitem__` 内用逐样本的 `np.random.default_rng([seed, i])` 播种（并为加载器的洗牌次序播种 `np.random.seed`）：
:end_tab:

:begin_tab:`pytorch`
`DataLoader` 以 `base_seed + worker_id` 播种每个工作进程的 PyTorch、`random` 与全局 NumPy RNG，但 `Dataset` 上私有的 `np.random.default_rng()` 属性会在 fork 的工作进程间被相同克隆，除非经 `worker_init_fn` 用 `torch.utils.data.get_worker_info().seed` 重新播种：
:end_tab:

:begin_tab:`tensorflow`
`tf.data` 在单进程内运行并行线程并接受显式种子（`Dataset.shuffle(buffer_size, seed=0)`），从设计上避免 fork-RNG 复制：
:end_tab:

:begin_tab:`jax`
JAX 中工作进程收到显式键，经 `jax.random.split(key, num_workers)` 派生、`jax.random.fold_in(key, epoch)` 折入，除非把同一个键交给两个工作进程，否则不可能意外共享状态。
:end_tab:
```{.python .input #reproducibility-inspection-dataloader-workers-2}
%%tab mxnet
class NoisyData(gluon.data.Dataset):
    """Eight examples whose values are random draws, as in augmentation."""
    def __init__(self, draw):
        self.draw = draw  # draw(i) returns the value of example i

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.draw(i)

def load(draw):  # the workers exit when the loader is deleted
    loader = gluon.data.DataLoader(NoisyData(draw), batch_size=4,
                                   num_workers=2)
    return [[round(x, 3) for x in batch.tolist()] for batch in loader]

print(load(lambda i: np.random.random()))  # NumPy's global generator
print(load(lambda i: np.random.default_rng([0, i]).random()))  # per example
```

```{.python .input #reproducibility-inspection-dataloader-workers-2}
%%tab pytorch
class NoisyData(Dataset):
    """Eight examples whose values are random draws, as in augmentation."""
    def __init__(self):
        self.rng = np.random.default_rng()  # the dataset's own generator

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.rng.random()

def seed_worker(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)  # this worker's seed

for init_fn in (None, seed_worker):
    loader = DataLoader(NoisyData(), batch_size=4, num_workers=2,
                        worker_init_fn=init_fn,
                        multiprocessing_context='fork',  # copies of this one
                        generator=torch.Generator().manual_seed(0))
    print([[round(x, 3) for x in batch.tolist()] for batch in loader])
```

```{.python .input #reproducibility-inspection-dataloader-workers-3}
%%tab tensorflow
ds = tf.data.Dataset.range(8).shuffle(8, seed=0).batch(4)
print([b.numpy().tolist() for b in ds])  # epoch 1
print([b.numpy().tolist() for b in ds])  # epoch 2: reshuffled, still seeded
ds = tf.data.Dataset.range(8).shuffle(8, seed=0).batch(4)
print([b.numpy().tolist() for b in ds])  # rebuilt pipeline: epoch 1 again
```

:begin_tab:`mxnet, pytorch`
不逐工作进程或逐样本重新播种时，两个工作进程在第一行输出相同的“随机”数；正确播种后，第二行给出互不相同且可复现的抽取。
:end_tab:

### 随机性作为值

上面每个工作进程的 bug，都源于隐式可变的生成器状态在幕后被隐式地复制或共享。函数式随机 API 把随机性当作显式的值，从而消除隐藏状态：每次随机调用都接收一个键，同一键调用两次返回相同的数，独立的流来自显式切分键。你仍可能意外复用键，但复用就明晃晃地写在代码里。代价是要把键传递给每个随机函数。全局种子只是同一契约的隐式简写，私有生成器对象则在需要处恢复显式的隔离。

:begin_tab:`jax`
JAX 的 `jax.random` 正是这么工作的。
:end_tab:

### 种子间的散布
:label:`subsec_seed_spread`

现在测量本节开头提到的种子间方差。下面在 GPU 上以五个种子（0 到 4）在 Fashion-MNIST 上训练 softmax 回归（:numref:`sec_softmax_concise`）三个 epoch，播种所有涉及的生成器，并返回每次运行的最终验证准确率与权重。

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab mxnet
def train_classifier(seed, data):
    mnp.random.seed(seed)  # initialization, on every device
    np.random.seed(seed)  # the loader's shuffle order
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1], model.net.weight.data().copy()

data = d2l.FashionMNIST(batch_size=256)
runs = [train_classifier(seed, data) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab pytorch
def train_classifier(seed, data):
    torch.manual_seed(seed)  # initialization and shuffle order
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1], model.net[1].weight.detach().cpu()

data = d2l.FashionMNIST(batch_size=256)
runs = [train_classifier(seed, data) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab tensorflow
def train_classifier(seed, data):
    tf.keras.utils.set_random_seed(seed)  # initialization and shuffle order
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, data)
    return (trainer.history['val_acc'][-1],
            tf.identity(model.net.layers[1].kernel))

data = d2l.FashionMNIST(batch_size=256)
runs = [train_classifier(seed, data) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

```{.python .input #reproducibility-inspection-seed-spread-1}
%%tab jax
class KeyedFashionMNIST(d2l.FashionMNIST):
    """Fashion-MNIST whose shuffle order is drawn from a key."""
    def __init__(self, key, batch_size=256):
        super().__init__(batch_size)
        self.key = key

    def get_dataloader(self, train):
        X, y = self.train if train else self.val
        X = (X[..., None] / 255).astype(np.float32)  # channel axis last
        return d2l.ArrayLoader((X, y.astype(np.int32)), self.batch_size,
                               shuffle=train, key=self.key)

def train_classifier(seed):
    key_init, key_order = jax.random.split(jax.random.key(seed))
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1,
                                  rngs=nnx.Rngs(key_init))
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, KeyedFashionMNIST(key_order))
    return trainer.history['val_acc'][-1], model.net.kernel[...]

runs = [train_classifier(seed) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

尽管五次运行执行完全相同的代码与超参数，其最终准确率在 81% 附近散布一到四个百分点，证实单次运行 0.3 点的跳变纯属噪声。可靠的实证比较总是报告多种子上的均值与散布。

为验证差异确实只由种子选择驱动，我们重跑 `seed=0`，把准确率与每个权重都和第一次运行对比：

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab mxnet
acc, w = train_classifier(0, data)
print('same accuracy:', acc == runs[0][0],
      '| same weights:', bool((w == runs[0][1]).all()),
      f'| largest difference {float(mnp.abs(w - runs[0][1]).max()):.2g}')
```

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab pytorch
acc, w = train_classifier(0, data)
print('same accuracy:', acc == runs[0][0],
      '| same weights:', torch.equal(w, runs[0][1]),
      f'| largest difference {(w - runs[0][1]).abs().max().item():.2g}')
```

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab tensorflow
acc, w = train_classifier(0, data)
diff = float(tf.reduce_max(tf.abs(w - runs[0][1])))
print('same accuracy:', acc == runs[0][0],
      '| same weights:', bool(tf.reduce_all(w == runs[0][1])),
      f'| largest difference {diff:.2g}')
```

```{.python .input #reproducibility-inspection-seed-spread-2}
%%tab jax
acc, w = train_classifier(0)
print('same accuracy:', acc == runs[0][0],
      '| same weights:', bool(jnp.array_equal(w, runs[0][1])),
      f'| largest difference {float(jnp.abs(w - runs[0][1]).max()):.2g}')
```

重跑与第一次运行的验证准确率完全一致。是否每个权重都逐位一致，取决于 GPU 是否以固定顺序对浮点数求和——这不是种子能控制的（:numref:`subsec_deterministic_arithmetic`）。

:begin_tab:`tensorflow`
在 GPU 上，TensorFlow 的偏置梯度归并以非确定的线程次序求和，因此两次同种子的 GPU 运行可能在最低几位上相差约 $10^{-6}$。
:end_tab:
## 确定性算术
:label:`subsec_deterministic_arithmetic`

种子决定一次运行抽取*哪些*随机数，却管不着浮点算术*如何*组合它们。由于每次浮点加法都舍入到最近的可表示值，浮点加法*不*满足结合律：改变求和顺序可能改变结果。

三个 float32 数让这个效应一望即知。在 $10^8$ 附近，相邻 float32 数相距 8（:numref:`sec_numerics`），因此 $-10^8 + 1$ 又舍回 $-10^8$：

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab mxnet
a, b, c = [mnp.array(v, dtype='float32') for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab pytorch
a, b, c = [torch.tensor(v, dtype=torch.float32) for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab tensorflow
a, b, c = [tf.constant(v, dtype=tf.float32) for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-1}
%%tab jax
a, b, c = [jnp.array(v, dtype=jnp.float32) for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

只是挪动一下括号，答案就从 `1.0` 变成 `0.0`。在长归约中，差异更微妙却无处不在：把一百万个浮点数正向求和与反向求和，最低几位上的差异是家常便饭。

在固定线程数的 CPU 上，归约次序通常恒定，因此播种后的运行干净地重复。GPU 上则成千上万线程并行竞争，若干快速内核（包括嵌入梯度、scatter-add、某些卷积反向传播与归约）经*原子加法*累积部分结果，落地次序随线程完成的先后而定。因此同一 GPU 上两次同种子的运行可能在最低几位分道扬镳，混沌的梯度步最终把这点差异放大成肉眼可见的损失曲线分歧。每个框架都提供确定性模式（或替代内核）来强制固定求和次序，通常牺牲一些速度。下面我们在 GPU 的*scatter-add*上直接观察：把一百万个随机数两次累进十个桶。

:begin_tab:`mxnet`
`MXNET_ENFORCE_DETERMINISM=1` 只约束 cuDNN 卷积算法，GPU 上 `npx.index_add` 仍非确定；把 scatter-add 改写成 one-hot 矩阵乘法可使用固定次序的 cuBLAS 归约：
:end_tab:

:begin_tab:`pytorch`
`torch.use_deterministic_algorithms(True)` 把 `index_add_` 等运算切换到确定性内核（若不存在则抛 `RuntimeError`）：
:end_tab:

:begin_tab:`tensorflow`
`tf.config.experimental.enable_op_determinism()` 为进程其余部分强制确定性 GPU 内核（如 `tf.math.unsorted_segment_sum`）：
:end_tab:

:begin_tab:`jax`
Passing `compiler_options={'xla_gpu_deterministic_ops': True}` to `jax.jit` (or setting `XLA_FLAGS=--xla_gpu_deterministic_ops=true`) forces deterministic XLA GPU reductions:
:end_tab:
```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab mxnet
if npx.num_gpus() > 0:
    src = mnp.random.normal(0, 1, (2**20,), device=npx.gpu())  # the numbers
    idx = mnp.random.randint(0, 10, (2**20,), device=npx.gpu())  # their bins
    sums = {'index_add': lambda: npx.index_add(
                mnp.zeros(10, device=npx.gpu()), idx.reshape(1, -1), src),
            'one-hot matmul': lambda: npx.one_hot(idx, 10).T @ src}
    for name, scatter_add in sums.items():
        a, b = scatter_add(), scatter_add()
        print(f'{name:15s} bitwise equal: {bool((a == b).all())}, '
              f'largest difference {float(mnp.abs(a - b).max()):.2g}')
else:
    print('no GPU: on a CPU these sums add in a fixed order')
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab pytorch
if torch.cuda.is_available():
    src = torch.randn(2**20, device='cuda')  # a million numbers
    idx = torch.randint(0, 10, (2**20,), device='cuda')  # their bins
    for deterministic in (False, True):
        torch.use_deterministic_algorithms(deterministic)
        a, b = [torch.zeros(10, device='cuda').index_add_(0, idx, src)
                for _ in range(2)]
        print(f'deterministic {deterministic!s:5}: bitwise equal '
              f'{torch.equal(a, b)}, largest difference '
              f'{(a - b).abs().max().item():.2g}')
    torch.use_deterministic_algorithms(False)
else:
    print('no GPU: on a CPU this sum adds in a fixed order')
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab tensorflow
if tf.config.list_physical_devices('GPU'):
    src = tf.random.normal((2**20,))  # a million numbers
    idx = tf.random.uniform((2**20,), maxval=10, dtype=tf.int32)  # their bins
    for deterministic in (False, True):
        if deterministic:
            tf.config.experimental.enable_op_determinism()
        a, b = [tf.math.unsorted_segment_sum(src, idx, 10) for _ in range(2)]
        print(f'deterministic {deterministic!s:5}: bitwise equal '
              f'{bool(tf.reduce_all(a == b))}, largest difference '
              f'{float(tf.reduce_max(tf.abs(a - b))):.2g}')
else:
    print('no GPU: on a CPU this sum adds in a fixed order')
```

```{.python .input #reproducibility-inspection-determinism-and-its-price-2}
%%tab jax
def scatter_add(idx, src):
    return jnp.zeros(10).at[idx].add(src)

if jax.default_backend() == 'gpu':
    src = jax.random.normal(d2l.get_key(), (2**20,))  # a million numbers
    idx = jax.random.randint(d2l.get_key(), (2**20,), 0, 10)  # their bins
    for deterministic in (False, True):
        f = jax.jit(scatter_add, compiler_options={
            'xla_gpu_deterministic_ops': deterministic})
        a, b = f(idx, src), f(idx, src)
        print(f'deterministic {deterministic!s:5}: bitwise equal '
              f'{bool(jnp.array_equal(a, b))}, largest difference '
              f'{float(jnp.abs(a - b).max()):.2g}')
else:
    print('no GPU: on a CPU this sum adds in a fixed order')
```

未启用确定性时，同一 GPU 数据上两次连续的 scatter-add 在几百量级的和上相差千分之几；换用确定性内核后，两次调用逐位一致。

:begin_tab:`tensorflow`
打开开关后，随机运算必须带种子，因为从操作系统自播种的运算同样非确定。清掉全局种子即可演示这条规则：
:end_tab:

```{.python .input #reproducibility-inspection-determinism-and-its-price-3}
%%tab tensorflow
tf.config.experimental.enable_op_determinism()  # no-op if already on
tf.random.set_seed(None)  # forget the global seed for a moment
try:
    tf.random.normal((2,))
except RuntimeError as e:
    print(str(e).split('.')[0])
# determinism stays on and needs a seed, though not a particular one
tf.keras.utils.set_random_seed(random.SystemRandom().getrandbits(31))
```

记住逐位可复现性的适用范围：它只在单台机器、同一软件栈与硬件配置上成立；没有框架承诺跨库升级、不同 GPU 架构或 CPU vs. GPU 的逐位一致。逐位确定性是极有价值的*调试*工具，可用二分法找出两次运行开始分化的确切一步。科学上的可复现性则更宽松也更强：任何真正的改进（“这个架构改动提升了准确率”）都必须在多个种子上稳健成立，并像 :numref:`subsec_seed_spread` 那样以均值与散布报告（约 81%，散布 1–4 点）。与 16 位格式一样（:numref:`sec_numerics`），任何换个种子或末位舍入就翻转的结论都需要更强的证据。

## 用钩子检视模型

可靠地复现一个 bug 证明它真实存在，却不能回答它*在网络的哪里*起源。往每层的 `forward` 方法里插打印既笨拙，对不想 fork 源码的第三方库模型也不可行。*钩子*（hook）干净地解决这个问题：它是从模型外部注册的回调，框架在层执行前后自动调用。

:begin_tab:`mxnet`
`block.register_forward_hook(f)` 在 `__call__` 内 `forward` 之后运行 `f(block, inputs, output)`（`register_forward_pre_hook` 则在其之前运行）。
:end_tab:

:begin_tab:`pytorch`
`module.register_forward_hook(f)` 在 `__call__` 内 `forward` 之后运行 `f(module, inputs, output)`（返回新张量即可替换输出）。
:end_tab:

:begin_tab:`tensorflow`
Keras 没有外部钩子 API；我们或者构建一个暴露函数式图中间符号张量的二级 `tf.keras.Model`，或者在自定义 `call` 内记录张量。
:end_tab:

:begin_tab:`jax`
`nnx.capture(net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)` 在一次函数式调用中捕获每个子模块的返回值，无需修改模型代码。
:end_tab:
![作为流水线的 `__call__` 包装器：输入流经前向钩子、forward、钩子，到达输出；两个钩子阶段相对 forward 的实线蓝色为虚线橙色，并有一条从钩子阶段指向观察者的侧箭头，观察者可以捕获、检查或修改。](../img/bg-hooks.svg)
:label:`fig_bg_hooks`

在检视示例中，我们构建一个八块、宽 64 的残差堆叠，夹在 20 输入层与 10 输出头之间（:numref:`sec_model_construction`），每块计算 $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$，权重以 Xavier 初始化（:numref:`subsec_xavier`）、偏置为零。我们有意不给这个网络播种，使每次运行都抽取新的随机权重，因此下文的诊断数值都以典型区间的形式给出。

:begin_tab:`mxnet`
上面的播种运行把 MXNet 的全局生成器留在了固定状态，这也会固定本模型的权重，因此单元格先从操作系统的熵重新播种生成器。
:end_tab:

:begin_tab:`pytorch`
上面的播种运行把 PyTorch 的全局生成器留在了固定状态，这也会固定本模型的权重，因此单元格先用 `torch.seed()` 从操作系统的熵重新播种。
:end_tab:

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab mxnet
mnp.random.seed(random.SystemRandom().getrandbits(31))  # from the OS

class ResidualBlock(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(nn.Dense(num_hiddens, activation='relu'),
                      nn.Dense(num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential()
net.add(nn.Dense(64), *[ResidualBlock(64) for _ in range(8)], nn.Dense(10))
net.initialize(init.Xavier())  # Xavier weights, zero biases
```

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab pytorch
torch.seed()  # a fresh seed from the operating system

class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(num_hiddens, num_hiddens),
                                  nn.ReLU(),
                                  nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential(nn.Linear(20, 64),
                    *[ResidualBlock(64) for _ in range(8)],
                    nn.Linear(64, 10))
for m in net.modules():
    if isinstance(m, nn.Linear):  # Xavier weights, zero biases
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)
```

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab tensorflow
def dense(num_outputs, **kwargs):  # Xavier weights, zero biases
    return tf.keras.layers.Dense(
        num_outputs, kernel_initializer='glorot_uniform', **kwargs)

class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            dense(num_hiddens, activation='relu'), dense(num_hiddens)])

    def call(self, X):
        return X + self.body(X)

inputs = tf.keras.Input(shape=(20,))
taps = [dense(64)(inputs)]  # keep every intermediate tensor
for _ in range(8):
    taps.append(ResidualBlock(64)(taps[-1]))
outputs = dense(10)(taps[-1])
net = tf.keras.Model(inputs, outputs)
```

```{.python .input #reproducibility-inspection-hooks-looking-inside}
%%tab jax
xavier = nnx.initializers.xavier_uniform()  # biases start at zero

class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=xavier,
                       rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=xavier,
                       rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)

rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 64, kernel_init=xavier, rngs=rngs),
                     *[ResidualBlock(64, rngs=rngs) for _ in range(8)],
                     nnx.Linear(64, 10, kernel_init=xavier, rngs=rngs))
X = jax.random.normal(d2l.get_key(), (256, 20))
```

### 激活统计
:label:`subsec_activation_stats`

:numref:`sec_init_param` 中我们手工循环遍历各块、测量跨深度的激活标准差。有了钩子，只消几行就能在 256 个标准正态输入的小批量上、从未修改的模型中收集完全相同的剖面：

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab mxnet
stats, handles = [], []

def record(block, inputs, output):
    stats.append((type(block).__name__, output.std().item()))

for m in net:
    handles.append(m.register_forward_hook(record))
net(mnp.random.normal(0, 1, (256, 20)))
for h in handles:
    h.detach()
for name, std in stats:
    print(f'{name:15s} std {std:.2f}')
```

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab pytorch
stats, handles = [], []

def record(module, inputs, output):
    stats.append((type(module).__name__, output.detach().std().item()))

for m in net:
    handles.append(m.register_forward_hook(record))
net(torch.randn(256, 20))
for h in handles:
    h.remove()
for name, std in stats:
    print(f'{name:15s} std {std:.2f}')
```

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab tensorflow
probe = tf.keras.Model(inputs, taps + [outputs])  # same layers, same weights
X = tf.random.normal((256, 20))
names = ['Dense'] + ['ResidualBlock'] * 8 + ['Dense']
for name, out in zip(names, probe(X)):
    print(f'{name:15s} std {float(tf.math.reduce_std(out)):.2f}')
```

```{.python .input #reproducibility-inspection-capturing-activation-statistics}
%%tab jax
_, inter = nnx.capture(
    net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)
for k, layer in enumerate(net.layers):
    out = inter['layers'][k]['__call__'][0]
    print(f'{type(layer).__name__:15s} std {out.std():.2f}')
```

激活标准差随深度稳步攀升：输入层之后约 0.7，第八个块之后约 3–4.5，与理论高度吻合。Xavier 初始化给 $20 \to 64$ 输入层的权重方差 $2/84$，产生输出方差 $20 \cdot 2/84 \approx 0.48$（标准差 0.69）。每个残差块随后加回一个近似不相关的主体输出，其方差为输入方差的一半（第一个线性层保持方差，ReLU 把均方减半，第二个线性层保持它），把总方差在每个块上乘 $1.5$（标准差乘 $\sqrt{1.5} \approx 1.22$）。跨八个块，$0.69 \times 1.5^4 \approx 3.5$，正落在实测中间。这正是 :numref:`sec_init_param` 的方差增长分析（此处因子为 $1.5$，He 初始化下为 $2$），再次说明深层残差分支为何受益于缩小输出投影。

:begin_tab:`mxnet`
两条规则让钩子不泄漏：钩子内保存的任何张量都要 `.detach()`（否则整个 autograd 图会跨步骤驻留内存），检视完成后务必移除钩子句柄（`h.detach()`）。
:end_tab:

:begin_tab:`pytorch`
两条规则让钩子不泄漏：钩子内保存的任何张量都要 `.detach()`（否则整个 autograd 图会跨步骤驻留内存），检视完成后务必移除钩子句柄（`h.remove()`）。
:end_tab:

:begin_tab:`tensorflow`
`probe(X)` 不给模型附加任何持久状态，事后无需 detach 或移除。
:end_tab:

:begin_tab:`jax`
`nnx.capture` 不给模型附加任何持久状态，事后无需 detach 或移除。
:end_tab:
### NaN 查找器
:label:`subsec_nan_finder`

当训练损失在第 40,000 步突然变成 NaN，你的第一个诊断问题是*哪一层发出了第一个非有限值？*给每个叶子层挂一个有限性检查钩子，一次前向传播就能锁定元凶，因为钩子按前向执行次序触发。为测试我们的探测器，我们故意向第三个残差块（索引 3）的一个权重注入 NaN：

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab mxnet
def make_finite_check(name):
    def check(block, inputs, output):
        if not mnp.isfinite(output).all():
            raise RuntimeError(f'first non-finite output in {name}')
    return check

leaves = ([('0', net[0])]
          + [(f'{k}.body.{j}', net[k].body[j])
             for k in range(1, 9) for j in (0, 1)]
          + [('9', net[9])])
handles = [blk.register_forward_hook(make_finite_check(name))
           for name, blk in leaves]
saved = net[3].body[1].weight.data()[0, 0].item()
net[3].body[1].weight.data()[0, 0] = float('nan')  # break one layer
try:
    net(mnp.random.normal(0, 1, (2, 20)))
except RuntimeError as e:
    print(e)
for h in handles:
    h.detach()
net[3].body[1].weight.data()[0, 0] = saved  # restore the weight
```

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab pytorch
def make_finite_check(name):
    def check(module, inputs, output):
        if not torch.isfinite(output).all():
            raise RuntimeError(f'first non-finite output in {name}')
    return check

handles = [m.register_forward_hook(make_finite_check(name))
           for name, m in net.named_modules()
           if len(list(m.children())) == 0]  # leaf modules only
saved = net[3].body[0].weight[0, 0].item()
with torch.no_grad():
    net[3].body[0].weight[0, 0] = float('nan')  # break one layer
try:
    net(torch.randn(2, 20))
except RuntimeError as e:
    print(e)
for h in handles:
    h.remove()
with torch.no_grad():
    net[3].body[0].weight[0, 0] = saved  # restore the weight
```

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab tensorflow
class Checked(tf.keras.Model):
    def __init__(self, layers):
        super().__init__()
        self.seq, self.first_bad = layers, None  # a plain list is tracked

    def call(self, X):
        for layer in self.seq:
            X = layer(X)
            if self.first_bad is None and not bool(
                    tf.reduce_all(tf.math.is_finite(X))):
                self.first_bad = layer.name
        return X

checked = Checked([dense(64)]
                  + [ResidualBlock(64, name=f'block{k}') for k in range(1, 9)]
                  + [dense(10)])
_ = checked(tf.random.normal((2, 20)))  # build the weights
checked.seq[3].body.layers[0].kernel[0, 0].assign(float('nan'))  # break one
_ = checked(tf.random.normal((2, 20)))
print('first non-finite output in', checked.first_bad)
```

```{.python .input #reproducibility-inspection-a-nan-finder}
%%tab jax
saved = net.layers[3].body.layers[0].kernel[0, 0]
net.layers[3].body.layers[0].kernel[0, 0] = float('nan')  # break one layer
_, inter = nnx.capture(
    net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)

def get_path(tree, path):
    for key in path:
        tree = tree[key]
    return tree

for path, module in nnx.iter_modules(net):
    if isinstance(module, nnx.Linear):
        out = get_path(inter, path)['__call__'][0]
        if not jnp.isfinite(out).all():
            print('first non-finite output in', path)
            break

net.layers[3].body.layers[0].kernel[0, 0] = saved  # restore the weight
```

钩子立即识别出第 3 块中损坏的层，而层类内部一行打印都没加。
当然，抓住一个植入的 NaN 是干净的演示场景；在真实的训练崩溃中，查找器指向的是第一个*症状*，而根本原因（例如失控的激活增长最终导致溢出）可能早在几层之前就开始了。

### 梯度检视

我们可以同样精细地监控反向传播。既然前向激活在我们的八个残差块上不断增长，梯度是否会反向增长？以 256 个标准正态输入的均方输出为损失，我们记录每个残差块输出处的梯度范数，以及第 3 块第一个线性层的权重与偏置梯度范数。

:begin_tab:`mxnet, jax`
为在没有反向钩子的情况下检视中间输出的梯度，我们给每个块的输出加一个零张量 `Z`，并对 `Z` 求导：
:end_tab:

:begin_tab:`pytorch`
`module.register_full_backward_hook(f)` 在 `backward()` 期间调用 `f(module, grad_input, grad_output)`（按反向拓扑次序触发，从最后一块到第一块）：
:end_tab:

:begin_tab:`tensorflow`
`tape.gradient(loss, [acts[1:], net.trainable_variables])` 一次调用即可对中间函数式输出与可训练变量求梯度：
:end_tab:
```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab mxnet
X = mnp.random.normal(0, 1, (256, 20))
zeros = [mnp.zeros((256, 64)) for _ in range(8)]  # one per block output
for Z in zeros:
    Z.attach_grad()
with autograd.record():
    H = net[0](X)
    for k, Z in enumerate(zeros, start=1):
        H = net[k](H) + Z
    loss = (net[9](H) ** 2).mean()
loss.backward()
print('block output gradients:',
      ' '.join(f'{float(mnp.linalg.norm(Z.grad)):.3g}' for Z in zeros))
layer = net[3].body[0]  # block 3, first layer
print(f'weight {float(mnp.linalg.norm(layer.weight.grad())):.3g}, '
      f'bias {float(mnp.linalg.norm(layer.bias.grad())):.3g}')
```

```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab pytorch
X = torch.randn(256, 20)
grad_norms, handles = [], []
def record(module, grad_input, grad_output):
    grad_norms.append(grad_output[0].norm().item())  # store a number
for block in net[1:-1]:
    handles.append(block.register_full_backward_hook(record))
net.zero_grad()
(net(X) ** 2).mean().backward()
for h in handles:
    h.remove()
# The hooks fire in backward order, last block first
print('block output gradients:',
      ' '.join(f'{g:.3g}' for g in reversed(grad_norms)))
layer = net[3].body[0]  # block 3, first layer
print(f'weight {layer.weight.grad.norm().item():.3g}, '
      f'bias {layer.bias.grad.norm().item():.3g}')
```

```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab tensorflow
with tf.GradientTape() as tape:
    *acts, out = probe(X)  # every layer's output, then the stack's
    loss = tf.reduce_mean(out ** 2)
block_grads, grads = tape.gradient(
    loss, [acts[1:], net.trainable_variables])
print('block output gradients:',
      ' '.join(f'{float(tf.norm(g)):.3g}' for g in block_grads))
kernel, bias = grads[10:12]  # block 3, first layer
print(f'kernel {float(tf.norm(kernel)):.3g}, bias {float(tf.norm(bias)):.3g}')
```

```{.python .input #reproducibility-inspection-backward-hooks-and-beyond}
%%tab jax
def loss_fn(model, zeros):  # zeros: added to each block's output
    H = model.layers[0](X)
    for block, Z in zip(model.layers[1:-1], zeros):
        H = block(H) + Z
    return (model.layers[-1](H) ** 2).mean()

zeros = [jnp.zeros((256, 64)) for _ in range(8)]
grads, block_grads = nnx.grad(loss_fn, argnums=(0, 1))(net, zeros)
print('block output gradients:',
      ' '.join(f'{float(jnp.linalg.norm(g)):.3g}' for g in block_grads))
layer = grads['layers'][3]['body']['layers'][0]  # block 3, first layer
print(f"kernel {float(jnp.linalg.norm(layer['kernel'][...])):.3g}, "
      f"bias {float(jnp.linalg.norm(layer['bias'][...])):.3g}")
```

从第八块向第一块反着读，输出梯度范数每块增长约 $1.2\times$ 到 $1.4\times$（整个堆叠五到六倍），与正向 $1.22\times$ 的增长互为镜像，原因完全相同：反向传播中，每个残差块把分支梯度加回跳连梯度。孤立的参数梯度范数本身意义不大，但跨深度比较、或跨训练步跟踪它们，消失或爆炸的动态立刻显现（见练习）。

记住这些调试工具能解决什么、不能解决什么：它们无法让两台不同的机器逐位一致，单次运行也无法判定一个实验增益是否真实（那需要跨多种子比较分布）。然而与可恢复的检查点（:numref:`sec_read_write`）结合，你如今拥有复现一次失败任务直至崩溃、并挂上诊断钩子隔离确切成因层的全部要件。

打开本章的 80 亿参数语言模型并没有变小（fp32 下仍重 32 GB），但框架处理它的方式已不再有任何黑箱。从配置构建架构、审计参数与缓冲、初始化深堆叠、构建自定义层与梯度、以混合精度训练、保存崩溃安全的检查点、管理 GPU 内存、检视运行中的训练——全都作用在同一棵模块树上。带着这套工程工具箱，我们准备转向围绕真实数据结构构建的架构，从 :numref:`chap_cnn` 的卷积神经网络开始。

## 小结

训练中的每个随机选择（初始化、洗牌、dropout、数据增广）都可追溯到由种子控制的伪随机数生成器；私有的生成器对象或显式键防止不相关的代码扰动某个流。由于浮点加法不满足结合律、并行 GPU 原子操作以任意线程次序求和，逐位可重复还需要确定性内核，且只在单台机器与软件栈上成立——逐位确定性是调试工具，而科学结论必须在多个种子上成立。最后，前向与反向钩子（及其各框架的等价物）让我们能在不修改的模型内部检视激活尺度、梯度范数与首次出现的 NaN。

## Exercises

:begin_tab:`mxnet`
1. [code] **残差方差预算。** 记 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 为 `net` 第 $k$ 块的输入、主体输出与输出，每个方差都在全部条目上取。在一个批次上，对每个 `ResidualBlock` 记录 $\mathbf{x}_k$ 的方差（用 `register_forward_pre_hook`，前向钩子收到的是参数元组，需自行解包）、$\mathbf{h}_k$ 的方差（用 `register_forward_hook`），以及 $\mathbf{b}_k$ 的方差（在其 `body` 上挂前向钩子）。:numref:`subsec_activation_stats` 表中的标准差之所以增长，是因为每个块把其主体的输出加回流上。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每个块的成立程度，并指出这个等式省略的项。
2. [code] **种子与数据加载。** ● 扩展 `train_once`，使其经 Gluon 的 `DataLoader` 以 `shuffle=True` 与 `num_workers=4` 加载数据，并在其顶部保留那一次 `mnp.random.seed(seed)` 调用。MXNet 没有生成器对象，因此数据集使用 NumPy：在 `__getitem__` 内给每个样本加噪声，噪声来自数据集构造器中创建的 `np.random.default_rng()` 对象。
    1. 预测两次同种子运行在洗牌次序与噪声上是否一致、四个工作进程是否抽取相同的噪声。从每处随机性的来源论证每个预测，然后逐一验证。
    1. 如本节那样从样本索引播种噪声、固定洗牌次序，并验证两次运行现在一致。此时每个样本在每个 epoch 收到相同的噪声，违背了增广的初衷。修改播种方式，使噪声逐 epoch 不同、又仍逐运行可复现。
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查改造成逐步训练监视器。重建 `net`，以学习率 1 的 SGD 在其输出与标准正态目标之间的均方误差上训练，使用一批固定的 256 个标准正态输入。报告第一个某层输出非有限的步数、以及按深度计的第一个这样的层。同时逐步检查损失，并报告它是否在任何层输出之前变为非有限。
4. [code] **梯度范数。** ● 重建 `net`，把其残差块内每个 `Dense` 层的权重乘 3，并以固定批次上的均方输出为损失。
    1. 如本节那样计算每个块输出梯度的范数，并从 `net.collect_params()` 计算每块的参数梯度范数。把两族范数对深度作图。
    1. 用层的输入与其输出梯度表达线性层权重的梯度。用该表达式解释两条深度剖面为何不同，并指出监控哪一族才能发现爆炸的反向信号。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

:begin_tab:`pytorch`
1. [code] **残差方差预算。** 记 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 为第 $k$ 块的输入、主体输出与输出，每个方差都在全部条目上取。在一个批次上，对每个 `ResidualBlock` 记录 $\mathbf{x}_k$ 的方差（用 `register_forward_pre_hook`，前向钩子收到的是参数元组，需自行解包）、$\mathbf{h}_k$ 的方差（在块上挂前向钩子），以及 $\mathbf{b}_k$ 的方差（在其 `body` 上挂前向钩子）。:numref:`subsec_activation_stats` 表中的标准差之所以增长，是因为每个块把其主体的输出加回流上。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每个块的成立程度，并指出这个等式省略的项。
2. [code] **种子与数据加载。** ● 扩展 `train_once`，使其经 `DataLoader` 以 `shuffle=True` 与 `num_workers=4` 加载数据，并在其顶部保留那一次 `torch.manual_seed(seed)` 调用。数据集在 `__getitem__` 内给每个样本加噪声，噪声来自数据集构造器中创建的 `np.random.default_rng()` 对象。请以独立脚本运行代码，因为以 `spawn` 启动（macOS 与 Windows 的默认值）的工作进程无法导入笔记本中定义的数据集类。
    1. 预测两次同种子运行在洗牌次序与噪声上是否一致、四个工作进程是否抽取相同的噪声。从每处随机性的来源论证每个预测，然后逐一验证。
    1. 给加载器加上本节的 `seed_worker` 与一个播种的 `generator`，并验证两次运行现在一致、各工作进程抽取的噪声不同。第二个 epoch 中样本收到的噪声与第一个 epoch 相同吗？从加载器何时抽取其基础种子、何时调用初始化器解释答案。

    *改编自 PyTorch 文档
    [Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading)。*
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查改造成逐步训练监视器。重建 `net`，以学习率 1 的 SGD 在其输出与标准正态目标之间的均方误差上训练，使用一批固定的 256 个标准正态输入。报告第一个某层输出非有限的步数、以及按深度计的第一个这样的层。同时逐步检查损失，并报告它是否在任何层输出之前变为非有限。
4. [code] **梯度范数。** ● 重建 `net`，把其残差块内每个线性层的权重乘 3，并以固定批次上的均方输出为损失。
    1. 如本节那样记录每个块输出梯度的范数。反向传播之后，计算每块的参数梯度范数，并把两族范数对深度作图。
    1. 用层的输入与其输出梯度表达线性层权重的梯度。用该表达式解释两条深度剖面为何不同，并指出监控哪一族才能发现爆炸的反向信号。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

:begin_tab:`tensorflow`
1. [code] **残差方差预算。** 覆写 `ResidualBlock` 的 `call`，使其暂存其输入、其主体输出与自身输出的方差；在一个批次上运行新建的 `Checked` 模型。记 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 为第 $k$ 块的这三个张量，每个方差都在全部条目上取。:numref:`subsec_activation_stats` 表中的标准差之所以增长，是因为每个块把其主体的输出加回流上。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每个块的成立程度，并指出这个等式省略的项。
2. [code] **种子与数据加载。** ● 在新进程中工作，因为本节已调用无法撤销的 `enable_op_determinism`。在 `Dataset.range(64)` 上构建一条 `tf.data` 管线：以 `shuffle(64, seed=0)` 洗牌、在一个 `num_parallel_calls=4` 的 `map` 中给每个元素加噪声；每次运行都以 `tf.keras.utils.set_random_seed(0)` 开头。
    1. 经 `tf.numpy_function` 从 NumPy 的全局生成器抽取噪声。预测默认 `deterministic=True` 下两次运行是否给同一元素附着相同噪声，并从随机性的来源论证预测。在五次运行上验证。
    1. 再各重复五次运行：一次在程序开始时调用 `tf.config.experimental.enable_op_determinism()`；一次不开它、但噪声改由以元素值播种的 `tf.random.stateless_normal` 抽取。解释每种结果。
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查改造成逐步训练监视器。重建 `Checked` 模型，以学习率 1 的 SGD 在其输出与标准正态目标之间的均方误差上训练，使用一批固定的 256 个标准正态输入。报告第一个某层输出非有限的步数、以及按深度计的第一个这样的层。同时逐步检查损失，并报告它是否在任何层输出之前变为非有限。
4. [code] **梯度范数。** ● 重建 `net`，把其残差块内每个 `Dense` 层的核乘 3，并以固定批次上的均方输出为损失。
    1. 如本节那样计算每个块输出梯度的范数，并从可训练变量的梯度计算每块的参数梯度范数。把两族范数对深度作图。
    1. 用层的输入与其输出梯度表达线性层核的梯度。用该表达式解释两条深度剖面为何不同，并指出监控哪一族才能发现爆炸的反向信号。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

:begin_tab:`jax`
1. [code] **残差方差预算。** 记 $\mathbf{x}_k$、$\mathbf{b}_k$ 与 $\mathbf{h}_k$ 为第 $k$ 块的输入、主体输出与输出，每个方差都在全部条目上取。用 `nnx.capture`（`method_outputs=nnx.Intermediate`）一次调用收集每层的输出与每个主体的输出。第 $k$ 块的输入是其前一层（的前置层）的输出。:numref:`subsec_activation_stats` 表中的标准差之所以增长，是因为每个块把其主体的输出加回流上。测量

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   对每个块的成立程度，并指出这个等式省略的项。
2. [code] **种子与数据加载。** ● 用纯 Python 模拟四工作进程的输入管线：把 64 个样本、20 特征的数据集切成四个分片（每个工作进程一片），让每个工作进程用 `jax.random.normal` 给其样本加高斯噪声。
    1. 用 `jax.random.split(key, 4)` 把一个基础键切分成逐工作进程的键、再用 `jax.random.fold_in` 折入 epoch 数来派生噪声键。验证同基础键的两次运行产生相同噪声。然后把工作进程数减到两个，检查每个样本是否仍收到相同的噪声。
    1. 改为每个样本派生键：先把 epoch 数折入基础键、再折入样本索引。重复两项检查，并解释哪种派生使样本的噪声与样本到工作进程的分配方式无关。
3. [code] **发散监视器。** ● 把 :numref:`subsec_nan_finder` 的有限性检查改造成逐步训练监视器。重建 `net`，以学习率 1 的 SGD 在其输出与标准正态目标之间的均方误差上训练，使用一批固定的 256 个标准正态输入。报告第一个某层输出非有限的步数、以及按深度计的第一个这样的层。同时逐步检查损失，并报告它是否在任何层输出之前变为非有限。
4. [code] **梯度范数。** ● 重建 `net`，把其残差块内每个线性层的核乘 3，并以固定批次上的均方输出为损失。
    1. 如本节那样计算每个块输出梯度的范数，并从 `nnx.grad` 返回的树计算每块的参数梯度范数。把两族范数对深度作图。
    1. 用层的输入与其输出梯度表达线性层核的梯度。用该表达式解释两条深度剖面为何不同，并指出监控哪一族才能发现爆炸的反向信号。
   :exlabel:`ex_reproducibility-inspection-gradient-norms`
:end_tab:

[Discussions](https://d2l.discourse.group/t/36759)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.8]{.kicker}

可复现性、调试与模型检视<br>**PRNG 种子与键 · 数据加载器工作进程 · 非结合的 GPU 原子操作 · 前向与反向钩子**
:::
:::

::: {.slide title="为什么可复现性与模型检视相辅相成"}
[科学有效性与抓 bug]{.kicker}

::: {.cols .vc}
::: {.col}
- **0.3 点的准确率提升是真是噪声？** *完全相同*的 Fashion-MNIST 训练脚本跑五次、只换随机种子，最终准确率散布 $1\text{--}4$ 个百分点。
- **损失为何在第 40,000 步变成 `NaN`？** 调试后期崩溃需要复现确切轨迹，并经非侵入的钩子检视各层激活/梯度。
:::

::: {.col .fig .big}
@fig:ch05-bg-repro-vs-debug
:::
:::
:::

::: {.slide title="随机性从哪里进入深度学习管线"}
[五个随机入口]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型与层的随机性：** 权重初始化（$\mathbf{W}_0$）与随机的前向掩码（Dropout $\boldsymbol{\xi}_j$）。
- **数据与工作进程的随机性：** 逐 epoch 的小批量洗牌、随机数据增广、以及 fork 的多进程数据加载器工作进程（不逐工作进程重新播种时，它们克隆完全相同的 NumPy RNG 状态）。
:::

::: {.col .fig .big}
@fig:ch05-bg-five-rng-sources
:::
:::
:::

::: {.slide title="播种使训练轨迹逐位重复" except="tensorflow"}
[全局种子 vs. 显式键]{.kicker}

给循环触碰的每个 PRNG 播种后，两次 `seed=0` 的运行产生逐位相同的损失与权重：

@!reproducibility-inspection-seeds-and-randomness

- **覆盖面提醒：** 框架种子**不会**播种 Python 的 `random` 或 NumPy 的 `np.random`——若你的数据集用 NumPy，也请显式播种它。
:::

::: {.slide title="播种使训练轨迹逐位重复" only="tensorflow"}
[全局种子 vs. 显式键]{.kicker}

给循环触碰的每个 PRNG 播种后，两次 `seed=0` 的运行产生逐位相同的损失与权重：

@!reproducibility-inspection-seeds-and-randomness

- **覆盖面提醒：** `tf.keras.utils.set_random_seed` 一并播种 Python 的 `random`、NumPy 的 `np.random` 与 TensorFlow；单用 `tf.random.set_seed` 只覆盖 TensorFlow。
:::

::: {.slide title="私有生成器对象防止流耦合"}
[隔离随机流]{.kicker}

::: {.cols .vc}
::: {.col}
- 私有的**生成器对象**（或切分的键）隔离一条随机流，使新增的调试调用永远不会平移下游的权重或批次：

@reproducibility-inspection-generator-objects
:::

::: {.col .fig}
@fig:ch05-bg-private-generators
:::
:::
:::

::: {.slide title="多工作进程 DataLoader 的 fork bug" only="pytorch,mxnet"}
[fork 的工作进程为何复制随机抽取]{.kicker}

`DataLoader` 经操作系统 `fork` 产生 `num_workers=2` 个进程时，每个工作进程继承数据集上任何 `np.random.default_rng()` 属性的相同克隆：

@!reproducibility-inspection-dataloader-workers-2

- **跨工作进程的相同批次（第 1 行）：** 不逐工作进程重新播种时，工作进程 0 与 1 生成完全相同的“随机”数，第一行的两个批次一模一样。
- **修法（第 2 行）：** 在 `worker_init_fn` 内用 `get_worker_info().seed` 重新播种每个工作进程的生成器（或按样本索引 `[base_seed, i]` 播种）。
:::

::: {.slide title="多线程数据管线中的确定性洗牌" only="tensorflow"}
[播种 tf.data 管线]{.kicker}

::: {.cols .vc}
::: {.col}
- TensorFlow 中，`tf.data` 在单进程内运行并行工作线程，并在 `.shuffle(buffer_size, seed=0)` 上接受显式 `seed=`：

@reproducibility-inspection-dataloader-workers-3
:::

::: {.col .fig}
@fig:ch05-bg-private-generators
:::
:::
:::

::: {.slide title="显式 PRNG 键消除隐藏的工作进程状态" only="jax"}
[作为纯值的随机性]{.kicker}

::: {.cols .vc}
::: {.col}
- **无状态的函数式键：** JAX 中 `jax.random.normal(key, shape)` 是 `key` 的纯确定性函数。
- **独立的工作进程流：** 经 `jax.random.split(base_key, num_workers)` 切分或 `jax.random.fold_in(base_key, idx)` 折入，使意外的流复制不可能发生。
:::

::: {.col .fig .big}
@fig:ch05-bg-private-generators
:::
:::
:::

::: {.slide title="在五次运行间测量种子间方差"}
[统计意义上的可复现性]{.kicker}

以相同代码与超参数、在五个种子（`0..4`）上把 softmax 回归在 Fashion-MNIST 训练 3 个 epoch，揭示随机优化的天然方差：

@!reproducibility-inspection-seed-spread-1

@!reproducibility-inspection-seed-spread-2

- **永远不要相信单种子的差值：** 最终验证准确率跨种子散布 $1\text{--}4$ 个百分点；总是报告多种子上的**均值 $\pm$ 标准差**。
:::

::: {.slide title="为什么浮点加法不满足结合律"}
[算术的皱纹]{.kicker}

::: {.cols .vc}
::: {.col}
- 由于每次浮点加法都舍到最近的可表示值，$(a + b) + c \neq a + (b + c)$：

@reproducibility-inspection-determinism-and-its-price-1

- **$10^8$ 处的淹没：** 在 $10^8$ 附近，相邻 `float32` 数相距 $8.0$，故 $10^8 + (-10^8 + 1.0) = 0.0$ 而 $(10^8 - 10^8) + 1.0 = 1.0$。
:::

::: {.col .fig}
@fig:ch05-bg-float-nonassociative
:::
:::
:::

::: {.slide title="GPU 原子归约与确定性内核开关"}
[同种子的 GPU 运行为何分化]{.kicker}

GPU 上，成千上万线程把部分和经**原子加法**累进共享的桶（`scatter_add`、`index_add_`、嵌入反向传播与卷积），落地次序随线程完成的先后而定：

@!reproducibility-inspection-determinism-and-its-price-2

- **启用逐位 GPU 确定性：** 打开确定性内核强制固定归约树，使连续的 GPU 运行逐位一致。
:::

::: {.slide title="逐位确定性 vs. 科学可复现性"}
[逐位可重复性的适用范围]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐位确定性是本地调试工具：** 只保证**一台机器、一种 GPU 架构、一个库版本**上的逐位一致，用于二分出 bug 或 `NaN` 出现的确切一步。
- **科学可复现性是统计性的：** 真正的建模改进必须跨多个随机种子（$N \ge 5$）成立，并经得起硬件间轻微的浮点重结合。
:::

::: {.col .fig .big}
@fig:ch05-bg-determinism-tiers
:::
:::
:::

::: {.slide title="用执行钩子做非侵入的模型检视"}
[从外部观察各层]{.kicker}

调试深网络或锁死的第三方库模型时，给每层的 `forward` 方法插 `print` 既笨拙又不可行。**钩子**从外部把 `__call__` 包装在每个子模块的执行周围：

![](../img/bg-hooks.svg){.nostretch width=85%}

- **`forward` 周围的流水线：** 调用 `net(X)` 会先运行已注册的前向钩子，执行 `forward(X)`，再把 `(module, inputs, output)` 交给已注册的后向钩子。
:::

::: {.slide title="构建用于检视的 8 块残差堆叠"}
[未缩放的 Xavier 残差堆叠]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们构建一个 8 块的残差 MLP（$20 \to 64 \to 8\text{ 个宽 } 64 \text{ 的块} \to 10$），以 Xavier 均匀权重与零偏置初始化。
:::

::: {.col .fig}
@fig:ch05-bg-xavier-res-15x
:::
:::
:::

::: {.slide title="代码中的 8 块残差堆叠"}
[未缩放的 Xavier 残差堆叠]{.kicker}

@-reproducibility-inspection-hooks-looking-inside
:::

::: {.slide title="跨深度剖析激活标准差"}
[前向钩子诊断]{.kicker}

给每个顶层模块挂上前向钩子，即可在 256 个标准正态输入的一次前向传播中捕获全部 10 层的激活增长剖面：

::: {.cols .vc}
::: {.col}
@!reproducibility-inspection-capturing-activation-statistics
:::

::: {.col}
- **跨块的稳步增长：** 输出标准差在 $20 \to 64$ 输入层后约为 $0.7$，第八个残差块后稳步攀升到约 $3.2\text{--}4.5$。
- **零模型改动：** 从外部捕获中间输出，干净地记录每块的输出尺度，而不改任何层定义。
:::
:::
:::

::: {.slide title="为什么 Xavier 残差块每块增长 √1.5 ≈ 1.22"}
[钩子测量的解析验证]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Var}[\mathbf{h}_k] \approx \text{Var}[\mathbf{x}_k] + \frac{1}{2}\text{Var}[\mathbf{x}_k] = 1.5\,\text{Var}[\mathbf{x}_k]$$

- **主体为何贡献 $\frac{1}{2}\text{Var}[\mathbf{x}_k]$：** 第一个 $64 \to 64$ Xavier 层保持方差（$1\times$），ReLU 把均方减半（$\frac{1}{2}\times$），第二个 Xavier 层保持那半个（$\frac{1}{2}\times$）。
- **与钩子精确吻合：** 从约 $0.69$ 出发、跨 8 块每块乘 $\sqrt{1.5} \approx 1.225$，预测 $0.69 \times 1.5^4 \approx 3.5$。
:::

::: {.col .fig}
@fig:ch05-bg-xavier-res-15x
:::
:::
:::

::: {.slide title="不泄漏钩子的两条黄金法则" only="pytorch,mxnet"}
[防止 autograd 内存泄漏]{.kicker}

::: {.cols .vc}
::: {.col}
1. **保存的张量始终 `.detach()`（或用 `.item()` 提取标量）：** 把活的激活张量 `output` 直接追加进 Python 列表，会让整个反向计算图跨步骤驻留 GPU 内存。
2. **用完始终移除钩子句柄（`h.remove()` / `h.detach()`）：** 在 `finally` 块内注销回调，使其不延续到未来的前向传播。
:::

::: {.col .fig .big}
@fig:ch05-bg-hook-memory-leak
:::
:::
:::

::: {.slide title="一次前向传播定位第一个 NaN 层"}
[自动化的 NaN 陷阱]{.kicker}

由于前向钩子按精确的执行次序触发，给每个叶子层挂上有限性检查（`isfinite(output).all()`）会立即中断并点名第一个发出 `inf` 或 `NaN` 的层：

@!reproducibility-inspection-a-nan-finder
:::

::: {.slide title="跨深度监控反向梯度范数"}
[反向钩子与梯度流]{.kicker}

在反向传播期间检视每个残差块输出处的梯度范数，呈现前向激活增长的精确镜像：

@!reproducibility-inspection-backward-hooks-and-beyond

- **反向放大（每块 $\times 1.2\text{--}1.4$）：** 由于每个残差块的反向传播把分支雅可比加回跳连，输出梯度范数从第 8 块传回第 1 块时增长 $5\text{--}6\times$。
:::

::: {.slide title="概念自查：确定性、方差增长与钩子"}
[概念自查]{.kicker}

用三个问题检验你的诊断功力：

1. 训练脚本开头用 `0` 播种框架 PRNG。数据集在 `__init__` 中创建 `self.rng = np.random.default_rng()`、并在 `__getitem__` 中加高斯噪声。两次单进程运行会一致吗？`fork` 之下有 4 个数据加载器工作进程时会怎样？
2. 在我们的 Xavier 初始化残差堆叠中，激活标准差每块增长 $\sqrt{1.5} \approx 1.225$。多少块之后激活标准差超过输入层后的 $100\times$？
3. 训练中若前向钩子每步执行 `history.append(output)` 而不调用 `.detach()`，GPU 内存会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **单进程运行不一致**，因为 `np.random.default_rng()` 抽取新的操作系统熵、无视框架种子。**4 个 fork 的工作进程全部继承 `self.rng` 的相同克隆**、施加相同的噪声。
2. **$1.5^{k/2} \ge 100 \implies k \ge \frac{2 \ln 100}{\ln 1.5} \approx 22.7$（23 块）。**
3. **内存耗尽（OOM）崩溃：** 每个 `output` 把自己整个 autograd 图与中间激活永久留在 `history` 里。
:::
:::

::: {.slide title="小结：可复现性、调试与检视"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **PRNG 播种与统计：** 播种框架、NumPy、Python `random` 与数据加载器工作进程；报告 $N \ge 5$ 个种子上的均值 $\pm$ 标准差。
- **逐位确定性：** 抓 bug 二分期间启用确定性 GPU 内核，把非结合的并行原子加法换成固定次序的归约。
- **执行钩子：** 从外部捕获前向激活与反向梯度（保存的张量要 detach、用完移除句柄），剖析尺度并捕捉第一个 `NaN` 层。
:::

::: {.col .fig .big}
@fig:ch05-bg-repro-summary
:::
:::
:::
