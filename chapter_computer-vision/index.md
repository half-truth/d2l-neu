# 计算机视觉（Computer Vision）

:label:`chap_cv`

无论是医疗诊断、自动驾驶车辆、摄像头监控，还是智能滤镜，计算机视觉领域的许多应用都与我们当前和未来的生活息息相关。
近年来，深度学习已成为提升计算机视觉系统性能的变革性力量。
可以说，最先进的计算机视觉应用几乎都离不开深度学习。
有鉴于此，本章将聚焦于计算机视觉领域，探讨近来在学术界和工业界颇具影响力的方法与应用。


在 :numref:`chap_cnn` 和 :numref:`chap_modern_cnn` 中，我们研究了计算机视觉中常用的各种卷积神经网络，并将其应用于简单的图像分类任务。
在本章的开头，我们将介绍两种可能提升模型泛化能力的方法，即*图像增强*（image augmentation）和*微调*（fine-tuning），并将它们应用于图像分类。
由于深度神经网络能够有效地以多个层级来表示图像，这种分层表示已被成功应用于*目标检测*（object detection）、*语义分割*（semantic segmentation）和*风格迁移*（style transfer）等各种计算机视觉任务。
沿着在计算机视觉中利用分层表示这一核心思路，我们将从目标检测的主要组件和技术开始。接下来，我们将展示如何使用*全卷积网络*（fully convolutional network）对图像进行语义分割。然后，我们将解释如何使用风格迁移技术生成类似本书封面的图像。
最后，我们将在两个流行的计算机视觉基准数据集上应用本章及前几章的内容，并以此为本章作结。

```toc
:maxdepth: 2

image-augmentation
fine-tuning
bounding-box
anchor
multiscale-object-detection
object-detection-dataset
ssd
rcnn
semantic-segmentation-and-dataset
transposed-conv
fcn
neural-style
kaggle-cifar10
kaggle-dog
```
