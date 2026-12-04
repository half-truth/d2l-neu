# 硬件
:label:`sec_hardware_buyers`

大多数读者在手头现有的任何 GPU 上运行本书的 notebook：一台笔记本、一个托管
notebook，或一块租来的显卡。迟早他们会问：要不要买一台机器，买哪一台。假设
你想在自己的文档上微调一个 80 亿参数的语言模型。规格表列出了几十个数字，而
看起来最快的显卡未必是能跑得动你的模型的那一块。

三个量几乎决定了每一次这样的选择：内存容量、内存带宽和计算吞吐量。
:numref:`sec_hardware` 解释了它们如何塑造一台机器的行为；本节要问的是该买什么。
方法是找到限制你工作负载的那个量，然后多买它。下文中的机器与价格是 2026 年
11 月的快照，会发生变化；方法不会。

**容量决定了什么根本跑得起来。** 训练要把权重、它们的梯度以及优化器状态放进
内存，总量是模型大小的数倍——要么在分布式数据并行（Distributed Data
Parallel, DDP）下跨 GPU 复制，要么在完全分片数据并行（Fully Sharded Data
Parallel, FSDP）与零冗余优化器（Zero Redundancy Optimizer, ZeRO）下跨 GPU
分片，如 :numref:`sec_training_systems` 所述。装不下的模型跑不起来，显卡再快
也不行。**带宽决定了模型生成文本有多快。** 每生成一个新词元，都要读取该词元
用到的每一个权重，外加键–值（KV）缓存，即注意力为所有先前词元保留的键和值
（:numref:`sec_kv-cache`，服务规模下的讨论见 :numref:`sec_model_serving`）。因此

$$
\textrm{decode tokens/s} \lesssim
\frac{\textrm{memory bandwidth}}{\textrm{bytes of active weights and KV cache}}.
$$
:eqlabel:`eq_hardware-buyers-decode`

8B 模型微调完成、权重被量化到 4 比特之后，短上下文下每个词元大约读取
4.5 GB，于是一块带宽 900 GB/s 的显卡每秒最多生成约 200 个词元。处理提示
（*预填充*，prefill）和训练则一次处理许多词元，并复用读到的每个权重，所以
限制它们的是算力。机器在每个维度上都相差一个数量级，且方向常常相反，因此
最好的机器取决于工作负载。

## 工作负载需求

购买要从工作负载出发，而不是从显卡出发。对训练而言，问题是峰值内存
（:numref:`fig_tools_memory_fit`）装不装得下：

![峰值训练内存，按 7B 模型以 BF16 加 Adam 训练的情形大致等比例绘制：梯度、优化器状态和激活叠加在参数之上，总和必须连同余量一起装进加速器内存。](../img/tools-memory-fit.svg)
:label:`fig_tools_memory_fit`

```{.python .input #hardware-memory-estimate}
def training_memory_gib(parameters_billion, weight_bytes=2,
                        gradient_bytes=2, optimizer_bytes=8,
                        activation_gib=6, workspace_gib=2):
    parameters = parameters_billion * 1e9
    state = parameters * (weight_bytes + gradient_bytes + optimizer_bytes)
    return state / 2**30 + activation_gib + workspace_gib

for b in [0.1, 1, 7]:
    print(f"{b:>4}B params: {training_memory_gib(b):6.1f} GiB")
```

7B 模型的完整微调需要约 86 GiB，超过任何消费级显卡的容量。QLoRA
:cite:`Dettmers.Pagnoni.Holtzman.ea.2023` 冻结权重，以 4 比特存储它们，并在
其旁训练小型适配器矩阵。它把同一任务的训练状态从 78 GiB 降到约 4 GiB，因此
一些 7B 适配器微调能装进 16 GB 显卡。至于推断，我们对本节的每台机器应用
解码上界：

```{.python .input #hardware-decode-bound}
bandwidth_gbs = {"RTX 5070 Ti": 896, "RTX 3090 (used)": 936,
                 "RTX 5090": 1792, "RTX PRO 6000": 1792,
                 "DGX Spark": 273, "Strix Halo": 256,
                 "M5 Max": 614, "M5 Ultra": 1200, "H100 SXM": 3350}
active_gb = 4.5   # 8B model at 4-bit, including cache traffic
for device, bw in sorted(bandwidth_gbs.items(), key=lambda kv: -kv[1]):
    print(f"{device:>16s}: <= {bw / active_gb:5.0f} tok/s")
```

实际速度取决于算子（kernel），但这个上界往往能预测排序。DGX Spark 和
Strix Halo 主机的带宽几乎相同，解码速率也相近
（:numref:`subsec_hardware-buyers-unified`），尽管 Spark 的价格约是后者的两倍，
算力也大得多。

![离散 GPU 以中等容量换取极高的带宽；统一内存机器则颠倒了这个取舍。租用的数据中心 GPU（H100）位居带宽轴之首；菜单上没有任何机器能到达右上角——容量与带宽双高的区域。](../img/tools-hardware-menu.svg)
:label:`fig_tools_hardware_menu`

:numref:`fig_tools_hardware_menu` 把代表性机器放到这两个坐标轴上。它们构成两个
家族：离散 GPU 快而小；统一内存系统大而慢。工作站级的 RTX PRO 6000 以高昂
的价格在两者之间架起桥梁。

## 用于训练的离散 GPU
:label:`subsec_hardware-buyers-training`

对许多训练和微调工作负载而言，一块离散 NVIDIA GPU 提供高内存带宽和广泛的
软件支持，包括本书的框架、FlashAttention、量化算子，以及租用机器上常见的
CUDA 技术栈。

### RTX 5070 Ti 与二手 RTX 3090

作为第一台训练机，内存容量定下了底线。RTX 5070 Ti（16 GB GDDR7，
896 GB/s，300 W）发布时定价 \$749，截至 2026 年 11 月售价约 \$1,100–1,300。
16 GB 能跑本书的每一个单 GPU notebook——其中最大的峰值接近 13 GiB——并容纳
7–8B 模型的 QLoRA 微调；一块 12 GB 显卡排除掉的配置要多得多。内存价格左右着
台式机的其余部分：64 GB DDR5 约 \$1,000–1,200，与显卡价格相当。二手
RTX 3090（24 GB，936 GB/s，约 \$1,250–1,450）内存更多、带宽相近，但它功耗
350 W，没有 FP8 和 FP4 张量核心，不带保修，且其二手价格在 2026 年一路上涨。

### RTX 5090 工作站

当 16 或 24 GB 不够用时，台式机上的下一步是 32 GB。RTX 5090（32 GB GDDR7，
1.79 TB/s，575 W）定价 \$1,999，但截至 2026 年 11 月，新卡售价约
\$6,000–8,000，彼时供货稀缺。它是最快的消费级显卡：约一半于 H100 的带宽、
FP8 与 FP4 张量核心，以及足以支撑约 2B 参数的完整微调和约 30B 的 QLoRA
微调的显存。NVIDIA 为其指定 1000 W 的整机电源，机箱必须带走 575 W 的热量，
电路必须承载整个系统。一套均衡的配置（:numref:`fig_tools_workstation`）还会
加上 16 核 CPU、64–128 GB 内存和高速 NVMe 存储，合计约 \$8,500–12,500。

![一台均衡的工作站为 GPU 供电，存放数据与检查点，并在负载下维持电源与散热。](../img/tools-workstation.svg)
:label:`fig_tools_workstation`

由两到四张二手 3090 组成的多 GPU 消费级系统可以累加显存容量。数据并行在
PCIe 上就能工作，但消费级主板只提供一条全带宽插槽，因此组装者为获得 PCIe
通道数会选择 Threadripper 或 EPYC 平台，双电源也很常见。3090 之后没有消费级
显卡带 NVLink，因此通信密集的张量并行扩展性很差。购买之前，先短期租用一台
多 GPU 节点（:numref:`sec_cloud_instances`），就能看出互连带宽是否限制了你的
工作负载。

## 用于推断的统一内存机器
:label:`subsec_hardware-buyers-unified`

![离散 GPU 在系统内存与显存之间拷贝；统一内存系统共享同一个地址空间，但容量与带宽仍是两个不同的约束。](../img/tools-memory-path.svg)
:label:`fig_tools_memory_path`

第二类机器回答的是另一个问题：不是训练能多快，而是你在家里能*运行*多大的
模型。这些系统让 GPU 直接访问一大块 LPDDR5X——笔记本和手机用的内存——它以
GDDR7 或 HBM 的零头带宽提供容量（:numref:`fig_tools_memory_path`）。解码上界
预言了这个取舍：大模型装得下，但解码慢。混合专家（MoE）模型对每个词元只
运行少数几个专家网络，所以只读取其激活的参数，解码快于总规模相近的稠密
模型。

:用于本地推断的统一内存机器（截至 2026 年 11 月）
:label:`tab_unified_memory`

| 机器 | 内存 | 带宽 | ≈ 价格 | 备注 |
|---|---|---|---|---|
| AMD Strix Halo 迷你主机（Ryzen AI Max+ 395） | 128 GB | 256 GB/s | \$3,400–4,400 | Framework、GMKtec、Minisforum、Beelink 等；Linux 上可用 ROCm 或 Vulkan |
| NVIDIA DGX Spark（GB10） | 64 或 128 GB | 273 GB/s | \$5,000（64 GB，来自 OEM 合作伙伴），\$6,950（128 GB） | CUDA 原生 Blackwell；预填充强劲；最多四台经 ConnectX-7 组成集群 |
| Mac Studio M5 Max | 最高 128 GB | 614 GB/s | \$2,500 起 | MLX 生态；基础款为 36 GB、460 GB/s |
| Mac Studio M5 Ultra | 96–512 GB | 1.2 TB/s | \$5,500 起 | 本级别中最大的内存与带宽 |
| MacBook Pro M5 Max | 最高 128 GB | 614 GB/s | \$3,600 起 | 笔记本中的 M5 Max；基础款为 36 GB、460 GB/s |

社区的实测大体遵循带宽排序。MoE 模型 gpt-oss-120b 有 117B 参数，但每个词元
只用其中约 5B。在 llama.cpp 基准测试中，它在 DGX Spark 上生成约 60 词元/秒，
在 Strix Halo 上约 50；M5 Ultra 的评测者用 Ollama 和 MLX 报告约 115–120。一个
4 比特的稠密 70B 模型每个词元要读约 40 GB，仅凭上界，它在 Spark 和 Strix
Halo 上就低于 7 词元/秒，在 M5 Ultra 上低于 30。机器在预填充上的差异更大：
在同一批 llama.cpp 基准中，Spark 的张量核心处理 2,048 词元提示的速度约为
Strix Halo 的两倍半。软件栈同样重要（Spark 上是 CUDA，Strix Halo 上是 ROCm
或 Vulkan，Apple 机器上是 MLX），所以要为你关心的模型实测。

## 工作站显卡
:label:`subsec_hardware-buyers-top-end`

既需要容量又需要带宽的买家——例如想在家里微调一个 70B 模型——就到了工作
站级别。RTX PRO 6000 Blackwell 以 5090 的 1.79 TB/s 塞进了 96 GB GDDR7。它于
2025 年发布，定价 \$8,565，截至 2026 年 11 月，NVIDIA 商店标价 \$16,000。一款
同显存的 300 W Max-Q 变体让四张卡共用一个机箱。两张卡合计 192 GB，足够 70B
未量化推断和 70B LoRA 微调；四张卡 384 GB，足以在 4 比特下运行数千亿参数的
MoE 模型。工作站显卡在 Ampere 一代之后失去了 NVLink，因此卡间流量走
PCIe 5.0，单向约 64 GB/s，比每张卡自己的内存慢近三十倍。数据并行和流水线
并行的工作负载能忍受这一点；张量并行则会慢下来。

面对这样的预算，先给替代方案定价。四张卡的 \$64,000 按 \$2 每小时的市价
（:numref:`tab_cloud_prices`）可租约 32,000 个 H100 小时。当有产出的小时数的
租金累计到等于购机价时，购买才回本：

```{.python .input #hardware-break-even}
purchase = 10500.0                  # an RTX 5090 workstation, Nov. 2026
rental_per_productive_hour = 2.00   # H100 marketplace rate
print(f"{purchase / rental_per_productive_hour:.0f} "
      "productive hours to break even")
```

按每天八小时产出计，5,250 小时约需 1.8 年，而一台放在家里的机器，闲置得比
主人预期的更多。电费、残值以及两台机器之间的速度差会改变这个数字
（:exref:`ex_hardware-break-even`）。另一边则是隐私、不用排队，以及一台可以
亲手拆装的硬件的价值。

## 最新数字的来源
:label:`subsec_hardware-buyers-current`

上文的价格会变，新的实测仍需交叉核对。装机建议和市价可看
[r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)（硬件汇总帖）和
[Level1Techs 论坛](https://forum.level1techs.com/)（多 GPU 装机记录、Strix
Halo 笔记）；Strix Halo 主机、DGX Spark 与二手服务器的评测见
[ServeTheHome](https://www.servethehome.com/)；可比数字见
[llama.cpp 讨论区](https://github.com/ggml-org/llama.cpp/discussions)里的基准
帖——它们在许多台机器上对同样的模型文件运行 `llama-bench`。Tim Dettmers 的
[指南](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)最后
更新于 2023 年，提供的是基于工作负载的方法，而非当前的型号推荐。GPU 问题的
许多搜索结果是引用估计值或杜撰基准的机器生成页面。请相信数据表、具名的
评测者，以及通过解码上界检验的数字。

## 小结

硬件选择要从起约束作用的物理量出发：内存容量决定什么根本跑得起来，内存
带宽决定自回归解码的速度（对词元生成速度的预测可精确到两倍以内），计算
吞吐量决定训练与提示预填充的速度。截至 2026 年 11 月，16 GB 的 RTX 5070 Ti
（约 \$1,100–1,300）可作为入门级离散训练卡；32 GB 的 RTX 5090（约
\$6,000–8,000）撑起一台对电源与散热要求可观的高端台式机；二手 RTX 3090则以
保修和更新的张量格式换得 24 GB 容量。统一内存系统（Strix Halo、DGX Spark 和
Apple 芯片）以更低的带宽提供大容量，颠倒了这一取舍，使稀疏混合专家模型
尤其有吸引力，而提示预填充则把带宽相近的机器区分开来。96 GB 的 RTX PRO
6000 级工作站卡以五位数的价格在两个家族之间架起桥梁，这一价格总应与等价的
云租用小时数相权衡。给你依赖的每个价格标注日期，并用数据表和一手社区基准、
而非合成的搜索页面交叉核对经验数字。

## 练习

1. [code] **训练内存。** `training_memory_gib` 给每个参数记 2 字节权重、
   2 字节梯度和 8 字节优化器状态，并加上激活和工作区的固定额度。
    1. 按 :citet:`Rajbhandari.Rasley.Ruwase.ea.2020` 的计法，Adam 的混合精度
       训练为每个参数保留 16 字节。`training_memory_gib` 的默认值漏掉了哪个
       张量？补上它之后，7B 模型的估计会如何变化？按两种计法，分别找出
       完整微调能装进 16、24、32 和 96 GB 显卡的最大模型，把显卡的 GB 当作
       GiB。
    1. LoRA :cite:`Hu.Shen.Wallis.ea.2021` 冻结预训练权重，并在其旁训练小型
       适配器矩阵。QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` 还把冻结
       的权重以 4 比特存储，外加每参数 0.127 比特的量化常数。给
       `training_memory_gib` 增加一个表示可训练参数比例的实参：冻结的参数
       只算它的存储字节，可训练的参数照旧计入权重、梯度和优化器状态。在
       可训练参数占 1%、激活与工作区取默认值的情况下，对一个 8B 模型求值
       该函数：一次是冻结 bf16 权重的 LoRA，一次是 QLoRA。哪一种微调能装进
       16 GB 显卡？装得下的那一种里，哪一项最大？
    1. 激活项并不是常数：它随每步词元数增长。采用逐块激活检查点
       （:numref:`subsec_mp-checkpointing`）时，模型只保留每个块的输入，即
       每词元 $d$ 个 bf16 值，外加重算期间一个块的激活——本子问题忽略
       后者。给第二个子问题的 QLoRA 微调赋予 Llama 3.1 8B
       :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 的形状：32 个宽度
       $d = 4096$ 的块，词表 128,256 个词元。每步多少词元能装进 16 GB 显卡
       留给激活的内存？
    1. 输出层还要为词表的每个条目和每个词元保留一个 bf16 logit 用于计算
       损失。把 logits 也计入后，每步能装多少词元？比较每词元的 logit 字节
       与每词元的块输入字节。
   :exlabel:`ex_hardware-training-memory`

1. **上下文长度与解码。** 每个解码步除了读取权重，还要读取所有先前词元的
   KV 缓存，这正是定义 `bandwidth_gbs` 的代码对 4 比特的 8B 模型按每词元
   `active_gb = 4.5` GB 计费的原因。一个有 $L$ 层、$H_\textrm{kv}$ 个维度为
   $d_h$ 的键值头的模型，为每个上下文词元存储
   $2 L H_\textrm{kv} d_h$ 个值，每层每个头一个键和一个值
   （:numref:`sec_kv-cache`）。Llama 3.1 8B
   :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 有 32 层、8 个维度 128 的键值头，
   其缓存以 bf16 保存。
    1. 计算每词元的缓存字节。`active_gb` 中 0.5 GB 的缓存流量对应多长的
       上下文？
    1. 在 4K、32K 和 128K 词元上下文下，给出 RTX 5070 Ti 和 M5 Ultra 上的
       解码速率上界，以及缓存在每词元读取字节中所占的份额。在哪些上下文
       下，权重与缓存仍能装进 16 GB 显卡？
    1. 把权重从 bf16 量化到 4 比特会将其字节数除以 4。这使 4K 上下文下的
       解码上界提高多少倍？128K 上下文下又是多少倍？这对工作负载使用长
       上下文的买家意味着什么？
   :exlabel:`ex_hardware-context-decode`

1. **混合专家解码。** 混合专家（MoE）模型存储许多专家网络，但对每个词元只
   运行其中少数几个，因此一个解码步只读取*激活的*参数。取一个 30B-A3B
   模型——300 亿参数中每个词元激活 30 亿——和一个稠密 30B 模型，二者权重
   均为 4 比特。忽略 KV 缓存。
    1. 用 :eqref:`eq_hardware-buyers-decode` 对 :numref:`tab_unified_memory`
       中每台机器给出两个模型的解码速率上界。哪些机器对每个模型的解码超过
       20 词元/秒——交互使用的常见门槛？
    1. 一个 4 比特的稠密 3B 模型每词元读取的字节与该 MoE 相同。相比这个
       稠密 3B 模型，MoE 让买家多付出了什么？`bandwidth_gbs` 中哪些卡能跑动
       该 MoE？
    1. gpt-oss-120b :cite:`OpenAI.2025` 的模型卡列出：其 36 个 MoE 层的专家
       中共 114.71B 参数，注意力参数 0.96B，以及大小相等、不共享嵌入与输出
       矩阵共 1.16B 参数。每层有 128 个专家，一个词元使用其中 4 个。专家以
       每参数 4.25 比特的 MXFP4 存储，其余权重均为 bf16。给定嵌入查找只读
       单行，计算一个解码步读取的字节数。给出 DGX Spark 和 Strix Halo 上的
       解码速率上界，并将上界与 :numref:`subsec_hardware-buyers-unified`
       报告的 llama.cpp 速率比较。
    1. DGX Spark 上的实测速率超过了你的上界。其背后的 llama.cpp 模型文件以
       59.02 GiB 存储 116.83B 参数。这一大小对专家之外权重的格式意味着什么？
       重算每个解码步的字节数，以及实测速率达到各上界的比例。DGX Spark 与
       Strix Halo 之间的比较，对“带宽是解码速度的预测因素”有何说明？
   :exlabel:`ex_hardware-moe-decode`

1. [code] **计入运营成本后的回本。** 计算回本的代码把 `purchase` 除以
   `rental_per_productive_hour`，即被拥有的机器在一小时内完成的工作的租用
   价格。
    1. 拥有的机器在每个产出小时还要耗电，事后还可以转售。写出购价 $C$、
       残值 $R$、负载下墙上功率 $p$、每千瓦时电价 $e$ 和每产出小时租金
       $r$ 之下的回本条件，并解出产出小时数 $H$。
    1. 以 \$3,000 的整机价、三年后 \$800 的残值和 450 W 的墙上功率，对
       :numref:`subsec_hardware-buyers-training` 的 RTX 5070 Ti 台式机求
       $H$，对比对象是 :numref:`tab_cloud_prices` 中 \$0.35 每小时的市售
       RTX 4090，电价 \$0.20 每千瓦时。假设 5070 Ti 每小时完成 4090 的
       70% 的工作。按每天八小时产出计，$H$ 需要多少年？
    1. 代码比较的是 5090 主机与 H100 级的租用价格，这把任一机器上的一小时
       当作等量的工作。用 :numref:`tab_gpu_specs` 估计在计算受限的训练和
       带宽受限的解码中，H100 每小时多做多少工作。对
       :numref:`subsec_hardware-buyers-training` 的 5090 装机，取价格区间
       中点、不计残值、墙上功率 900 W，重算两种工作负载下的 $H$。
   :exlabel:`ex_hardware-break-even`

1. **预填充对解码。** ● 一个请求先处理其提示（预填充），再逐词元生成回答
   （解码）。:numref:`subsec_hardware-buyers-unified` 报告 gpt-oss-120b 在
   DGX Spark 上以约 60 词元/秒解码，在 Strix Halo 上约 50 词元/秒。假设
   预填充在 DGX Spark 上为 2,400 提示词元/秒，在 Strix Halo 上为
   1,000 提示词元/秒，且每个回答有 500 词元。
    1. 在两台机器上，分别计算 500 词元提示的聊天请求与 30,000 词元提示的
       编码智能体请求的首词元时间和总时间。对每个请求，DGX Spark 快多少
       倍？128 GB 的 Spark 约是一台 Strix Halo 价格的两倍
       （:numref:`tab_unified_memory`）。对哪种工作负载，更高的价格更容易
       被证明划算？
    1. 按每激活参数、每词元 2 FLOPs 计（针对 gpt-oss-120b
       :cite:`OpenAI.2025` 的 5.13B 激活参数），并忽略注意力分数的 FLOPs。
       把两个预填充速率都换算成持续 FLOP/s。
    1. 以 512 词元为块处理提示的预填充，把块中某个词元用到的每个权重每块
       读一次。假设每个词元从一层的 128 个专家中均匀随机地选取它的 4 个
       专家，且与其他词元无关。一个块平均读取一层的多少个不同专家？用
       问题 :exref:`ex_hardware-moe-decode`c 的记账方法计算一个块读取的
       字节数，并用带宽给出每台机器预填充速率的上界。哪台机器在 512 词元
       的块下可能达到其假设的预填充速率？这对 DGX Spark 测量中的块大小有
       何含义？
    1. 换成 2,048 词元的块后，DGX Spark 预填充的带宽上界如何变化？为什么
       与激活参数相同的稠密模型相比，MoE 模型需要更长的块，其预填充才会
       变成计算受限的？

1. [extended] **校准解码上界。** ●● 小结声称 :eqref:`eq_hardware-buyers-decode`
   预测生成速度可精确到两倍以内。在你可及的硬件上检验这一说法，并把该上界
   替换为一个校准后的模型。一台笔记本 CPU 就够了，因为 llama.cpp 可以在
   CPU 上运行。
    1. 测量你的机器在大规模流式拷贝上能维持的带宽，并与数据表中的带宽
       比较。
    1. 用 llama.cpp 的 `llama-bench` 测量至少六种跨越模型规模与权重格式的
       配置的解码速率，例如参数量 1B、3B、8B、4 比特和 8 比特的稠密模型，
       外加一个 MoE 模型。按各自的参数量与格式算出每种配置每词元读取的
       字节，并把实测速率对上界作图。
    1. 拟合模型 $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$，其中
       $\beta$ 为第一个子问题的带宽，以估计解码实际达到的带宽比例 $\eta$
       与每词元的固定时间 $t_0$。哪些配置偏离拟合最远？为什么？
    1. 预测拟合未用过的一种配置的解码速率，以及 16K 词元上下文下的一种
       配置的速率——把 :exref:`ex_hardware-context-decode` 的缓存字节加上。
       把两者都测出来，并将你的预测误差与小结的两倍因子、以及
       :numref:`subsec_hardware-buyers-current` 所列来源中你这块硬件的已发表
       数字进行比较。

[讨论](https://d2l.discourse.group/t/36844)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.4]{.kicker}

硬件：内存容量、带宽上界、统一内存与总拥有成本<br>**training memory budget · decode bandwidth bound · discrete GDDR7 GPUs · unified LPDDR5X · MoE arithmetic · rent-vs.-buy break-even**
:::
:::

::: {.slide title="三个量决定每一次硬件购买"}
[Motivation]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 内存容量（GB / GiB）：**决定**什么根本跑得起来**——如果 $16N$ 的训练状态或推断权重 + KV 缓存超出 RAM/显存，FLOP/s 无从谈起。
- **2. 内存带宽（GB/s 或 TB/s）：**决定**模型生成词元有多快**（$\text{tok/s} \lesssim \beta / B_{\text{active}}$）。
- **3. 计算吞吐量（TFLOP/s）：**决定**训练与提示预填充的速度**——权重在这里被成百个词元复用。
:::

::: {.col .fig .big}
@fig:ch39-tools-three-hw-axes
:::
:::
:::

::: {.slide title="训练中的内存容量约束"}
[Capacity Budget]{.kicker}

为什么训练或完整微调需要的内存是为推断加载同一模型的 $4\times\text{--}8\times$ 倍？

::: {.cols .vc}
::: {.col}
- **混合精度 Adam 状态（$16\text{ B/param}$）：**
  - BF16 参数（$2\text{ B}$）+ BF16 梯度（$2\text{ B}$）。
  - FP32 主权重（$4\text{ B}$）+ 两个 FP32 Adam 动量 $m, v$（$8\text{ B}$）。
  - 没有单独的主副本时（$12\text{ B/param}$），仅状态就已达到 BF16 模型大小的 $6\times$。
- **激活与工作区：**为反向传播保存的前向激活（随批大小 $\times$ 序列长度扩展）加上 cuBLAS/cuDNN 草稿工作区，又在其上叠加数个 GiB。
:::

::: {.col .fig}
![](../img/tools-memory-fit.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="按模型规模估计峰值训练内存"}
[Full Fine-Tune vs. QLoRA]{.kicker}

我们的定容函数把参数状态（无主权重时 $12\text{ B/param}$，有主权重时 $16\text{ B/param}$）加上激活与工作区开销求和：

::: {.cols .vc}
::: {.col}
- **完整 7B 微调（$\approx 86\text{--}112\text{ GiB}$）：**超出每一块消费级台式 GPU（$16\text{--}32\text{ GB}$）。
- **QLoRA 如何把 7B–8B 装进 16 GB 显卡：**
  - 以 4 比特 NormalFloat 冻结基础权重（8B 为 $\sim 0.52\text{ B/param} \approx 4\text{ GiB}$）。
  - 在 $\sim 1\%$ 的参数上训练低秩适配器（$\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$），给激活和 logits 留下 $\sim 11\text{ GiB}$。
:::

::: {.col .fig}
@hardware-memory-estimate
:::
:::
:::

::: {.slide title="自回归解码的带宽上界"}
[Inference Roofline]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{decode tokens/s} \lesssim \frac{\beta}{B_w + B_{\text{kv}}(n)}$$

- **算例（4 比特的 8B 稠密模型）：**流式读取 $B_w = 4.0\text{ GB}$ 权重，外加 $B_{\text{kv}} \approx 0.5\text{ GB}$ 的 4K BF16 KV 缓存（合计 $4.5\text{ GB/token}$）。
- **为什么算力闲置：**在 $4.5\text{ GB}$ 上执行 $16\text{ GFLOPs}$ 得到 $I \approx 3.5\text{ FLOP/B}$——比 GPU 屋顶线点低 $40\times\text{--}85\times$。
:::

::: {.col .fig}
@fig:ch39-tools-decode-intensity
:::
:::
:::

::: {.slide title="用解码带宽上界为硬件排序"}
[Bandwidth Ordering]{.kicker}

把 $\beta / (4.5\text{ GB})$ 应用到消费级离散卡、统一内存主机和一台数据中心 H100 上，预测的生成速度可精确到两倍以内：

@-hardware-decode-bound

::: {.cols .vc}
::: {.col}
- **带宽设定天花板：**
  - H100 SXM（$3{,}350\text{ GB/s}$）将解码限制在 $\le 744\text{ tok/s}$。
  - RTX 5090 或 PRO 6000（$1{,}792\text{ GB/s}$）达到 $\le 398\text{ tok/s}$。
  - DGX Spark（$273\text{ GB/s}$）与 Strix Halo（$256\text{ GB/s}$）都停在 $\le 57\text{--}61\text{ tok/s}$ 附近，尽管 Spark 的价格是两倍、算力也大得多。
:::

::: {.col .narrow}
@!hardware-decode-bound
:::
:::
:::

::: {.slide title="长上下文如何把瓶颈移向 KV 缓存"}
[Long-Context Arithmetic]{.kicker}

::: {.cols .vc}
::: {.col}
$$B_{\text{kv}}(n) = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot 2\text{ B} \cdot n$$

- **Llama 3.1 8B（$128\text{ KiB/token}$）：**KV 缓存从 $4\text{K}$ 时的 $0.5\text{ GB}$（占流量的 $11\%$）涨到 $32\text{K}$ 的 $4.0\text{ GB}$（$50\%$），再到 **$128\text{K}$ 时的 $16.0\text{ GB}$**（占流量 $80\%$，溢出 16 GB 显卡）。
- **仅量化权重的收益递减：**4 比特权重在 $4\text{K}$ 上下文把解码提速 $3.6\times$，但在 $128\text{K}$ 下只有 $1.6\times$——除非 KV 缓存也被量化。
:::

::: {.col .fig}
@fig:ch39-tools-kv-context-growth
:::
:::
:::

::: {.slide title="本地硬件的两个家族"}
[The Hardware Landscape]{.kicker}

把机器放到**内存容量**（横轴）对**内存带宽**（纵轴）的平面上，会看到一道尖锐的架构分界：

::: {.cols .vc}
::: {.col}
- **消费级离散 GPU（左上）：**极快的 GDDR6X/GDDR7（$896\text{--}1792\text{ GB/s}$）配上中等的容量（$16\text{--}32\text{ GB}$）。训练与中小模型很快。
- **统一内存系统（右下）：**海量的 LPDDR5X 容量（$64\text{--}512\text{ GB}$）配上更低的带宽（$256\text{--}1200\text{ GB/s}$）。以较低的词元速率在本地运行超大模型。
- **工作站与数据中心卡（带宽轴的顶端）：**RTX PRO 6000（$96\text{ GB}$，$1.79\text{ TB/s}$）与租用的 H100（$80\text{ GB}$，$3.35\text{ TB/s}$）在中等容量下最快，价格为五位数；没有机器能到右上角。
:::

::: {.col .fig}
![](../img/tools-hardware-menu.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="入门离散训练显卡：5070 Ti 对比二手 3090"}
[16 GB to 24 GB Desktop Cards]{.kicker}

::: {.cols .vc}
::: {.col}
- **全新 RTX 5070 Ti（16 GB GDDR7，$896\text{ GB/s}$）：**以 $300\text{ W}$ 的功耗和零售保修，运行每一个单 GPU 的 D2L notebook（$< 13\text{ GiB}$）、7B–8B QLoRA，并具备原生 Blackwell **FP8/FP4** 张量核心。
- **二手 RTX 3090（24 GB GDDR6X，$936\text{ GB/s}$）：**以相近的市价（$\sim\$1{,}250\text{--}1{,}450$），用更新的 FP8/FP4 支持和保修换取 **$+8\text{ GB}$ 额外显存**。
:::

::: {.col .fig .big}
@fig:ch39-tools-5070ti-vs-3090
:::
:::
:::

::: {.slide title="高端台式训练：RTX 5090 工作站"}
[Balanced System Design]{.kicker}

升到 **$1.79\text{ TB/s}$ 的 32 GB GDDR7**（RTX 5090，2026 年 11 月市价 $\approx \$6{,}000\text{--}8{,}000$）可支撑 $\sim 2\text{B}$ 参数的完整微调和 $\sim 30\text{B}$ 的 QLoRA：

::: {.cols .vc}
::: {.col}
- **散热与供电包络：**仅 GPU 一卡就要散发 **$575\text{ W}$**；NVIDIA 指定 **$1000\text{ W}$** 电源、高风道机箱，以及专门的墙面电路容量。
- **喂饱 GPU（整机 $\approx \$8{,}500\text{--}12{,}500$）：**搭配 16 核 CPU、$64\text{--}128\text{ GB}$ DDR5 内存和高速 PCIe Gen4/5 NVMe SSD，让数据加载与检查点永远不成为算力的瓶颈。
- **消费级多 GPU 的极限：**3090 之后没有消费级显卡带 NVLink；不上 Threadripper/EPYC 平台，台式主板很少提供多条全带宽 x16 PCIe 通道。
:::

::: {.col .fig}
![](../img/tools-workstation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="统一内存架构：容量胜于带宽"}
[Local Large-Model Inference]{.kicker}

迷你主机或 Mac Studio 如何跑得动 RTX 5090 装不下的 70B 或 120B 语言模型？

::: {.cols .vc}
::: {.col}
- **消除 PCIe 拷贝瓶颈：**离散 GPU 在主机 DDR5 与一小块板载 GDDR7 显存之间经 PCIe 拷贝张量。
- **共享的 LPDDR5X 内存池：**统一内存系统让 CPU 与 GPU 核心都直接挂在一个宽总线的大容量 LPDDR5X 池（$64\text{--}512\text{ GB}$）上。
- **物理取舍：**你获得台式 GPU $4\times\text{--}16\times$ 的内存容量，代价是 RTX 5090 内存带宽的 $15\%\text{--}65\%$。
:::

::: {.col .fig}
![](../img/tools-memory-path.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="比较统一内存系统（2026 年 11 月）"}
[Unified-Memory Menu]{.kicker}

::: {.cols .vc}
::: {.col}
- **$256\text{--}273\text{ GB/s}$ 档（128 GB）：**AMD Strix Halo（$\sim\$3.4\text{K--}4.4\text{K}$）是最低价的 128 GB 主机；NVIDIA DGX Spark（$\$5\text{K--}7\text{K}$）则带来原生 CUDA 和 $2.4\times$ 更快的提示预填充。
- **$614\text{--}1{,}200\text{ GB/s}$ 档（Apple 芯片）：**Mac Studio / MacBook Pro M5 Max（$128\text{ GB}$，$614\text{ GB/s}$）与 M5 Ultra（最高 $512\text{ GB}$，$1.2\text{ TB/s}$）把统一内存的解码带宽提高到 2 倍乃至 4 倍。
:::

::: {.col .fig .big}
@fig:ch39-tools-unified-memory-tiers
:::
:::
:::

::: {.slide title="混合专家（MoE）为何在统一内存上大放异彩"}
[Dense vs. Sparse Decode]{.kicker}

::: {.cols .vc}
::: {.col}
- **稠密 70B（4 比特，每词元读 $\sim 40\text{ GB}$）：**装得进 128 GB 统一内存，但每词元读 $40\text{ GB}$，在 Strix Halo / Spark（$256\text{--}273\text{ GB/s}$）上慢到 $< 7\text{ tok/s}$。
- **MoE `gpt-oss-120b`（总 117B，每词元激活 5.1B）：**需要 $\sim 59\text{ GiB}$ 容量放下全部专家，但每词元只读 **$\sim 3\text{--}3.5\text{ GB/token}$**——在 Strix/Spark 上以 **$50\text{--}60\text{ tok/s}$** 解码，在 M5 Ultra 上 **$115\text{--}120\text{ tok/s}$**。
:::

::: {.col .fig .big}
@fig:ch39-tools-dense-vs-moe-decode
:::
:::
:::

::: {.slide title="预填充算力区分开带宽相同的机器"}
[Prompt Processing vs. Decode]{.kicker}

::: {.cols .vc}
::: {.col}
- **短聊天（500 词元提示 + 500 词元回复）：**解码带宽主导，DGX Spark（$273\text{ GB/s}$）与 Strix Halo（$256\text{ GB/s}$）用时相近（$8.5\text{ s}$ 对 $10.5\text{ s}$）。
- **30,000 词元的编码智能体提示：**预填充是计算受限的；Spark 的 Blackwell 张量核心以 $2{,}400\text{ tok/s}$ 对 $1{,}000\text{ tok/s}$ 预填充，把首词元时间从 **$30.0\text{ s} \to 12.5\text{ s}$**（快 $2.4\times$）。
:::

::: {.col .fig .big}
@fig:ch39-tools-spark-vs-strix-prefill
:::
:::
:::

::: {.slide title="工作站显卡与租买回本点"}
[Total Cost of Ownership]{.kicker}

**RTX PRO 6000 Blackwell** 塞进 **$1.79\text{ TB/s}$ 的 96 GB GDDR7**（$\$16{,}000$，2026 年 11 月）；四张 300 W Max-Q 卡以 $\$64{,}000$ 把 $384\text{ GB}$ 装进一个机箱，由 $64\text{ GB/s}$ 的 PCIe 5.0 互连。什么时候买胜过租？

::: {.cols .vc}
::: {.col}
- **简单回本：**把 $\$10{,}500$ 的 RTX 5090 工作站除以 $\$2.00/\text{hr}$ 的市售 H100 费率，得到 **$5{,}250$ 个产出小时**（每天 8 小时、天天运行，$\approx 1.8\text{ 年}$）。
- **计入电费、残值与相对速度 $s$ 的完整 TCO 回本：**
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  计入 H100 每小时约 $1.9\times$（带宽受限解码）到 $4.7\times$（计算受限训练）的工作量，以及 $0.9\text{ kW} \times \$0.20/\text{kWh}$ 的电费，会把回本推迟到每天 8 小时下的**约 4 年**（解码）或**约 15 年**（训练）。为了隐私、即取即用和摆弄硬件而买；为了突发性的规模而租。
:::

::: {.col .fig}
@hardware-break-even
:::
:::
:::

::: {.slide title="核验基准并滤除合成噪声"}
[Evidence Discipline]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{\text{rate}} = t_0 + \frac{\text{bytes read}}{\eta \cdot \beta}$$

- **物理合理性检验：**任何声称 $900\text{ GB/s}$ 的卡以 $45\text{ tok/s}$ 解码稠密 $35\text{ GB}$ 模型（$1{,}575\text{ GB/s} > 900\text{ GB/s}$）的博客，都违反了带宽上界。
- **校准的仿射模型与一手来源：**由标准化的 `llama-bench` 讨论、ServeTheHome/Level1Techs 评测和 `r/LocalLLaMA` 记录，拟合每词元开销 $t_0$ 与总线效率 $\eta \in [0.6, 0.85]$。
:::

::: {.col .fig}
@fig:ch39-tools-calibrated-decode-fit
:::
:::
:::

::: {.slide title="概念检验：硬件定容与屋顶线上界"}
[Check Your Understanding]{.kicker}

请算出这三道硬件定容题：

1. 你想用 LoRA（$1\%$ 可训练参数、$6\text{ GiB}$ 激活、$2\text{ GiB}$ 工作区）在 **16 GB RTX 5070 Ti** 上微调 Llama 3.1 8B。标准 LoRA（冻结 BF16 基础权重）装得下，还是你需要 QLoRA（冻结 4 比特基础权重）？
2. 比较稠密 30B 模型与 **30B-A3B MoE** 模型（总 $30\text{B}$ 参数、每词元激活 $3\text{B}$），二者均量化到 4 比特（$0.5\text{ B/param}$）。忽略 KV 缓存，Mac Studio M5 Max（$614\text{ GB/s}$）上的解码带宽上界是多少？
3. 30B-A3B MoE 模型每个词元只读 $1.5\text{ GB}$ 权重，为什么它却无法在 16 GB RTX 5070 Ti 上运行？
:::

::: {.slide title="概念检验：硬件定容与屋顶线上界（续）"}
[Check Your Understanding]{.kicker}

::: {.d2l-note}
**答案：**

1. **标准 BF16 LoRA 装不下：**仅冻结的 BF16 权重就要 $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$，加上 $1\text{ GiB}$ 适配器状态 $+ 8\text{ GiB}$ 激活/工作区 $\approx 23.9\text{ GiB} > 16\text{ GB}$。**QLoRA 轻松装下：**4 比特基础权重 $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ 适配器 $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$。
2. **稠密 30B** 每词元读 $15\text{ GB/tok}$ $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$。**30B-A3B MoE** 每词元读 $1.5\text{ GB/tok}$ $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$（快 $10\times$）。
3. **容量对带宽：**全部 $30\text{B}$ 参数（$\approx 15\text{ GB}$，加上 KV 缓存与运行时缓冲后 $> 16\text{ GB}$）必须常驻内存，因为下一个词元可能路由到任何专家。
:::
:::

::: {.slide title="小结：以工作负载驱动的硬件选型"}
[Key Takeaways]{.kicker}

| 工作负载画像 | 起约束作用的物理量 | 推荐硬件类别（2026 年 11 月） |
| :--- | :--- | :--- |
| **D2L notebook 与 7B–8B QLoRA** | $\ge 16\text{ GB}$ 显存 + CUDA 软件栈 | **RTX 5070 Ti（16 GB）**或**二手 RTX 3090（24 GB）** |
| **台式机训练与 30B QLoRA** | $32\text{ GB}$ 显存 + 高 GDDR7 带宽（$1.79\text{ TB/s}$） | **RTX 5090 工作站**（$1000\text{ W}$ PSU、64–128 GB 内存） |
| **本地 70B–120B MoE 推断（聊天）** | 低价购得的 $64\text{--}128\text{ GB}$ 容量 | **AMD Strix Halo（128 GB）**或 **Mac Studio M5 Max** |
| **本地 70B–120B MoE + 长提示智能体** | $128\text{ GB+}$ 容量 + 快速预填充 / 更高带宽 | **NVIDIA DGX Spark（128 GB）**或 **Mac Studio M5 Ultra（最高 512 GB）** |
| **本地 70B LoRA / 未量化 70B** | 全 $1.79\text{ TB/s}$ 带宽下的 $96\text{--}384\text{ GB}$ | **1–4$\times$ RTX PRO 6000（96 GB）**（先与租用 H100 的小时数比价） |
| **多 GPU 张量并行训练** | 高速 GPU 间互连（$450+\text{ GB/s}$） | **租用 NVLink 云节点**（消费级/工作站卡只有 $64\text{ GB/s}$ PCIe） |
:::
