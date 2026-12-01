# 遗留多 GPU 库（仅构建用，未列入目录）

<!--
本文件未列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为 notebook 渲染或执行：
`make lib`（`tools/build_lib.py`）只扫描其中的 `#@save` 块，
`gen_notebooks.py` 通过 `LIB_ONLY_FILES` 把它排除。
它承载 `split_batch` 与 `resnet18` 的 tensorflow 和 mxnet 变体。PyTorch/JAX
版 `resnet18` 在重建版 `multi-gpu-practice.md` 中；PyTorch 与 JAX 已不再有
`split_batch`（自 2026-11 起，`multiple-gpus.md` 让每块设备保留整套训练集，
改为切分每个小批次的索引），且没有 PyTorch/JAX notebook 用到它。
重建后的 Advanced 部分章节只带 PyTorch 与 JAX 标签，但 Image Models 部分
那些仍带四框架的 notebook 会导入这些符号：
  * `d2l.split_batch` (mxnet): `chapter_computer-vision/{image-augmentation,kaggle-cifar10,kaggle-dog}.md`
  * `d2l.resnet18` (tensorflow, mxnet): `chapter_computer-vision/image-augmentation.md`, `chapter_computer-vision/kaggle-cifar10.md`
  * `d2l.evaluate_accuracy_gpus` (mxnet): `chapter_computer-vision/{image-augmentation,kaggle-cifar10}.md`
`split_batch` 与 `evaluate_accuracy_gpus` 与其在 `multiple-gpus.md` /
`multiple-gpus-concise.md` 中的改造前形态逐字节相同。
`resnet18` 后来改过（2026-10，issue #101：去偏置的 stem 卷积，
BatchNorm 衰减 0.9、epsilon 1e-5，tensorflow 的 stem 与 head 用 He 初始化），
因此其消费者需要重新抓取输出。当 Image Models 部分去掉 TensorFlow 与
MXNet 标签后，可以删除本文件及其符号。
-->

<!-- 这些 label 不会渲染（本文件仅构建用，未列入
_quarto.yml/CHAPTER_NUMBERING）。它们存在只是为了让 `build_lib.py` 的
`find_section_label` 重新生成与 tf/mxnet 块在原驻地携带的相同
"Defined in :numref:`…`" docstring 后缀，使抽取出的 d2l/_blocks 分片
——以及由此决定的 Image Models tf/mxnet 消费者的新鲜度指纹——在移动后
保持逐字节一致。 -->
:label:`sec_multi_gpu`

**`split_batch`（仅 tensorflow、mxnet；PyTorch 与 JAX 均无此函数）。**

```{.python .input}
%%tab mxnet
def split_batch(X, y, devices):  #@save
    """Split `X` and `y` into multiple devices."""
    assert X.shape[0] == y.shape[0]
    return (gluon.utils.split_and_load(X, devices),
            gluon.utils.split_and_load(y, devices))
```

```{.python .input}
%%tab tensorflow
def split_batch(X, y, devices):  #@save
    """Split `X` and `y` into multiple devices."""
    assert X.shape[0] == y.shape[0]
    return (tf.split(X, len(devices)), tf.split(y, len(devices)))
```

:label:`sec_multi_gpu_concise`

**`resnet18`（仅 tensorflow、mxnet——PyTorch/JAX 版本见
`chapter_computational-performance/multi-gpu-practice.md` 中的 `#@save`）。**

```{.python .input}
%%tab mxnet
def resnet18(num_classes):  #@save
    """A slightly modified ResNet-18 model."""
    def resnet_block(num_channels, num_residuals, first_block=False):
        blk = nn.Sequential()
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.add(d2l.Residual(
                    num_channels, use_1x1conv=True, strides=2))
            else:
                blk.add(d2l.Residual(num_channels))
        return blk

    net = nn.Sequential()
    # This model uses a smaller convolution kernel, stride, and padding and
    # removes the max-pooling layer. The stem conv has no bias: the batch
    # normalization after it removes it
    net.add(nn.Conv2D(64, kernel_size=3, strides=1, padding=1,
                      use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))
    net.add(resnet_block(64, 2, first_block=True),
            resnet_block(128, 2),
            resnet_block(256, 2),
            resnet_block(512, 2))
    net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    return net
```

```{.python .input}
%%tab tensorflow
def resnet18(num_classes, in_channels=1):  #@save
    """A slightly modified ResNet-18 model built with Keras."""
    def resnet_block(num_channels, num_residuals, first_block=False):
        blk = tf.keras.Sequential()
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.add(d2l.Residual(num_channels, use_1x1conv=True,
                                     strides=2))
            else:
                blk.add(d2l.Residual(num_channels))
        return blk

    # He initialization, one initializer instance per layer
    he = lambda: tf.keras.initializers.VarianceScaling(
        2.0, 'fan_in', 'untruncated_normal')
    # Small stem conv without bias (the batch normalization after it removes
    # it) and no max-pooling. Running averages decay 0.9 and epsilon is 1e-5
    # (the Keras defaults are 0.99 and 1e-3)
    net = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, kernel_size=3, strides=1, padding='same',
                               use_bias=False, kernel_initializer=he()),
        tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        tf.keras.layers.Activation('relu'),
        resnet_block(64, 2, first_block=True),
        resnet_block(128, 2),
        resnet_block(256, 2),
        resnet_block(512, 2),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(num_classes, kernel_initializer=he()),
    ])
    return net
```

**`evaluate_accuracy_gpus`（仅 mxnet——即第 19 章 mxnet notebook
`image-augmentation.md` 与 `kaggle-cifar10.md` 经 `d2l.evaluate_accuracy_gpus`
调用的多 GPU 精度辅助函数；PyTorch/TF/JAX 则在原地评估）。**

```{.python .input}
%%tab mxnet
def evaluate_accuracy_gpus(net, data_iter, split_f=d2l.split_batch):  #@save
    """Compute the accuracy for a model on a dataset using multiple GPUs."""
    # Query the list of devices
    devices = list(net.collect_params().values())[0].list_ctx()
    # No. of correct predictions, no. of predictions
    metric = d2l.Accumulator(2)
    for features, labels in data_iter:
        X_shards, y_shards = split_f(features, labels, devices)
        # Run in parallel
        pred_shards = [net(X_shard) for X_shard in X_shards]
        metric.add(sum(float(d2l.accuracy(pred_shard, y_shard)) for
                       pred_shard, y_shard in zip(
                           pred_shards, y_shards)), labels.size)
    return metric[0] / metric[1]
```
