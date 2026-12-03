# 延伸阅读
:label:`sec_mdl-information-theory-further-reading`

本章的各主要小节只讨论我们能够干净地证明、并能在小例子上检验的结论。下面的每篇短文都从对应小节停下的地方继续，覆盖那些没有进入主线的相邻主题。如果你时间有限，先从三个在日常实践中出现得最直接的主题读起：模型校准（calibration）、缩放定律中不可约损失的常数，以及互信息估计量的偏差--方差权衡。Bits-back 编码也非常值得一读，只因为这个技巧实在太过巧妙。信道容量和信息几何则完全可以缓一缓，本书后续内容没有任何地方依赖本页。

## 熵与损失

### 训练后的校准

原则上，最小化总体对数损失就能恢复真实的条件类别概率（:numref:`subsec_mdl-irreducible-loss`），而这些概率自动是校准的。然而训练出的神经网络很少恰好停在那个最优点上。正如 :citet:`Guo.Pleiss.Sun.Weinberger.2017` 的著名观察，现代网络倾向于朝一个特定方向出错：它们过度自信。独热训练标签是主要元凶之一。因为这种标签奖励把获胜的 logit 无限地甩开其余的 logit（:numref:`sec_mdl-information_theory`），一旦网络完美地分类了训练集，它继续降低损失的唯一办法就是把 logits 推得越来越远。在训练后期，同一批作者观察到：留出集上的分类错误率保持平稳，而对数损失却开始攀升——网络过拟合的是它的概率估计，而不是它的决策。温度缩放（temperature scaling，:numref:`sec_classification`）只需在留出验证集上拟合一个标量，就能修复其中的大部分问题。这正是蒸馏中使用的同一个温度参数，在这里被重新用来软化过度自信的预测。

这样的事后重校准究竟能走多远？令 $\bar{\mathbf{p}}(\mathbf{q})$ 表示在模型输出概率向量 $\mathbf{q}$ 的所有输入中，真实的经验类别频率。由于任何交叉熵都可以分解为一个熵加上一个 KL 散度，在每个预测向量 $\mathbf{q}$ 处条件化地应用这一恒等式，就把留出对数损失拆成了两部分：

$$
\mathbb{E}\big[-\log q_y\big]
= \mathbb{E}_{\mathbf{q}}\big[D_{\textrm{KL}}\big(\bar{\mathbf{p}}(\mathbf{q}) \,\|\, \mathbf{q}\big)\big]
+ \mathbb{E}_{\mathbf{q}}\big[H\big(\bar{\mathbf{p}}(\mathbf{q})\big)\big].
$$

第一项以 nat 为单位度量失准（miscalibration）：当且仅当事件实际发生的频率与模型预测概率所声称的一致时，它才为零。第二项是即使我们知道了模型的预测之后，真实标签仍然剩下的不确定性。任何对预测概率的事后重映射都可以把第一项推向零，但永远无法降低第二项。温度缩放不过是这类重映射的一个单参数族，这使它极为简洁——不过单个标量无法修复一个对某些类别过度自信、对另一些类别又自信不足的模型。更一般地，每个真评分规则（proper scoring rule）都允许类似的分解：一个散度项加一个熵项 :cite:`Gneiting.Raftery.2007`。

### 相对于参考分布的熵

在 :numref:`subsec_mdl-differential-entropy` 中，我们见过微分熵的一个尴尬毛病：把单位从米换成厘米，它会向上平移 $\ln 100$。相比之下，KL 散度却纹丝不动，因为比率内的两个密度以同一因子缩放。我们可以通过相对某个参考密度 $m$ 来度量熵，赋予它同样的坐标不变性：定义 $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$。普通的微分熵 $h$ 只是 $m = 1$ 在我们碰巧选定的单位下的特例。因为“每米一个单位”的均匀密度与“每厘米一个单位”的均匀密度并不是同一个测度，所以那个 $\ln 100$ 的平移实际上是一次被隐藏的参考系变更。:citet:`Jaynes.1968` 把这种相对形式推导为在越来越细的网格上离散熵的极限；有了它，最大熵原理就取其自然形式：“在约束允许的范围内，尽量贴近参考测度。”只差一个符号，变分自编码器（:numref:`subsec_mdl-variational-bottleneck`）中的 KL 惩罚就是这种意义上的熵，其中先验扮演 $m$ 的角色，这也正是它在潜空间的光滑重参数化下保持不变的原因。

## 编码与压缩

### 不需要模型的压缩

:numref:`sec_mdl-coding-compression` 中的每个压缩器都依赖一个显式的概率模型来预测下一个符号。Lempel–Ziv 家族则完全取消了这一要求。LZ77 :cite:`Ziv.Lempel.1977` 把重复出现的子串替换成一个指向早前出现位置的短指针，而 LZ78 :cite:`Ziv.Lempel.1978` 在扫描文件的过程中即时构建短语字典。令人惊讶的是，这两个算法都是*普适的*：对任何平稳遍历的信源（粗略地说，就是其长期统计特性可以从一段长样本中显现出来的信源），随着文件增长，它们的平均码长都会趋近真实熵率，尽管事先没有任何人告诉它们关于信源的任何信息。然而在实践中，向该极限的收敛很慢。在《时间机器》上，`zlib`（把 LZ77 与霍夫曼编码配对使用）每字符用 $2.84$ 比特，而 :numref:`subsec_mdl-lm-compressor` 中那个根据前三个字符预测下一个字符的简单计数模型，已经降到了 $2.55$。

### Bits-Back 编码

像变分自编码器这样的潜变量模型无法直接驱动 :numref:`subsec_mdl-arithmetic-coding` 中的算术编码器。编码器需要精确的边缘概率 $p(x)$，而模型只给我们 ELBO（:numref:`sec_mdl-latent-em-elbo`），一个由近似后验 $q(z \mid x)$ 构造的 $\log p(x)$ 的下界。出人意料的是，这个下界仍然对应一个可达到的文件长度，这要归功于一个巧妙的对偶：解码一个压缩流在数学上与采样是同一回事。如果把随机比特喂给一个为 $q(z \mid x)$ 设计的解码器，它大约消耗 $\log_2 1/q(z \mid x)$ 比特，并输出一个从 $q$ 中抽取的潜样本 $z$。

*Bits-back 编码*把这个观察变成了一个实用方案。假设发送方已经拥有一个存放着之前数据点的压缩文件；因为良好的压缩消除了冗余，该文件末尾的比特与随机抛硬币无异。要编码一个新数据点 $x$，发送方从文件末尾“借”出 $\log_2 1/q(z \mid x)$ 比特，并用 $q(z \mid x)$ 对它们进行“解码”，从而抽取一个潜变量 $z$。随后发送方用 $p(x \mid z)$ 编码 $x$、用先验 $p(z)$ 编码 $z$，并把两者附加到文件上。接收方要解出 $x$ 时则倒转该过程：先用先验解码 $z$，再用 $p(x \mid z)$ 解码 $x$，然后用 $q(z \mid x)$ *重新编码* $z$，这恰好把借走的比特放回了原处。总体上，文件增长了 $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ 比特，又缩短了 $\log_2 1/q(z \mid x)$ 比特，因此在 $q$ 之下的期望净增长就是负的 ELBO。因为接收方必须以后进先出的顺序撤销发送方的操作，底层编码器必须表现得像一个栈。Bits-back 的论证本身可追溯到 :citet:`Wallace.1990` 和 :citet:`Hinton.Van-Camp.1993`，:citet:`Frey.Hinton.1997` 在传统算术编码（其行为像队列）之上用它构造了第一个能工作的编码器。非对称数值系统（asymmetric numeral systems）:cite:`Duda.2013` 天然基于栈，利用它们，:citet:`Townsend.Bird.Barber.2019` 用一个小的变分自编码器压缩 MNIST，速率几乎正好落在其负 ELBO 上。

### 超越两部分码的描述长度

:numref:`subsec_mdl-mdl` 中的两部分码以某个选定精度显式地编码模型参数，这使得总描述长度对参数空间离散化的精细程度敏感。*预quential*（prequential）码则完全避免发送任何参数。它改用迄今为止见到的数据点所拟合出的模型来编码每个数据点，正如 :numref:`subsec_mdl-lm-compressor` 中的自适应计数模型一样，于是学习模型的成本被直接吸收进数据的码长之中。:citet:`Blier.Ollivier.2018` 用 prequential 编码压缩深度神经网络的训练标签，得到的码长远短于两部分码或变分码（后者对网络权重应用 bits-back 编码）。即便按这种方式度量，一个严重过参数化的网络也能压缩它的标签。:citet:`Grunwald.2007` 同时发展了 prequential 码与归一化最大似然——后者是相对于事后选出的该类中最好模型、最小化最坏情况遗憾的编码。把这一压缩视角推向理论极端就得到 Kolmogorov 复杂度，即输出该数据的最短计算机程序的长度，它统一了所有这些想法，尽管它是出了名的不可计算 :cite:`Li.Vitanyi.2019`。

### 缩放定律中的常数

在 :numref:`sec_scaling-laws` 中，语言模型跨多个尺度的留出损失被建模为一个常数 $E$ 加上两个幂律项，一个随参数量衰减，另一个随训练 token 数衰减 :cite:`hoffmann2022training`。人们很想把 $E$ 解读为自然文本的真实熵，而且在最好的情况下，$E$ 确实对应每 token 的熵率（:numref:`subsec_mdl-entropy-rate`），即任何期望损失都无法跌破的下限。然而在实践中，$E$ 只是一个拟合出的回归常数，是从全部都远高于它的损失外推得到的，并不是对熵率的直接测量。更早的工作，如 :citet:`kaplan2020scaling`，拟合了完全没有可加常数的类似缩放曲线——这种近似在规模足够大时必然会失效，因为损失不可能降到熵的下限之下。还要记住，$E$ 是按 token 度量的：在不同分词器下拟合出的常数，必须先都换算成每字节比特数（:numref:`subsec_bits-per-byte`）才能直接比较。

## 比较分布

### Rényi 散度与隐私

当我们反复运行一个随机化算法时，它关于单条训练记录会泄露多少？差分隐私把这个泄露形式化为：算法在仅差那一条记录的两个数据集上的输出分布之间的一个散度。因为差分隐私 SGD 在每一步梯度中都注入噪声，并要运行数千次迭代，我们需要一个能在独立步骤之间干净地复合的散度。$\alpha$ 阶 Rényi 散度 :cite:`Renyi.1961`，

$$
D_\alpha(P\|Q) = \frac{1}{\alpha - 1}\log\sum_x p(x)^\alpha q(x)^{1-\alpha},
$$

就具有这一性质。注意对数位于求和之*外*，而 f-散度是把其凸函数用在求和之内。由于求和在独立坐标上是因式分解的，对数把那个乘积变成和，因此 $D_\alpha$ 在独立步骤上干净地相加，这一点与 KL 散度相同，而与 $\chi^2$ 或全变差距离不同。Rényi 差分隐私 :cite:`Mironov.2017` 为单步带噪更新给出 $D_\alpha$ 的界，然后在整个训练过程中对该界求和。虽然 KL 散度同样逐步相加，但它只平均地控制对数密度比 $\log(p(x)/q(x))$。由于 $D_\alpha$ 随 $\alpha$ 单调递增——从 $\alpha \to 1$ 时的 KL 散度，插值到 $\alpha \to \infty$ 时的最坏情况对数比——选取更大的阶 $\alpha$ 还能防范罕见但高泄露的输出。:citet:`Van-Erven.Harremoes.2014` 给出了这些极限与不等式的详尽清单，而 :numref:`sec_mdl-divergences-distances` 的习题 :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d 则把 $D_\alpha$ 与 $\alpha$-散度联系起来。

### 信息几何

在 :numref:`sec_mdl-divergences-distances` 中，一次快速的泰勒展开表明：$q_{\boldsymbol\theta + \mathbf{h}}$ 与 $q_{\boldsymbol\theta}$ 之间的每个光滑 f-散度在二阶上都归结为二次型 $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$，其中 $\mathbf{I}$ 是 Fisher 信息矩阵。这看上去可能像是一个代数巧合，但 Chentsov 定理表明它不可能是别的样子。一个正定二次型给每个无穷小步长 $\mathbf{h}$ 赋予一个长度，把分布的空间变成一个黎曼流形（它度量的是局部步长，而 :numref:`sec_mdl-what-is-a-divergence` 中的度量度量的是两个分布之间的全局距离）。对有限集合上的分布，Chentsov 证明：在把原始数据替换为其充分统计量时仍保持不变的黎曼度量，不计正数因子就只有 Fisher 信息这一个 :cite:`Cencov.1982`。每个 f-散度都共享这一不变性：由于无需知道 $\boldsymbol\theta$ 就能从充分统计量重采样出数据，:numref:`subsec_mdl-f-div-data-processing` 的数据处理不等式在两个方向上都适用，从而迫使等号成立。因此，任何光滑 f-散度的局部二次近似必是 Fisher 信息的倍数。沿以这种几何度量长度的梯度步前进就得到自然梯度，K-FAC 以每层一个 Kronecker 积来近似它（:numref:`subsec_mdl-preconditioning-ladder`），而 :numref:`sec_ppo` 的 KL 信赖域在二阶上正是这一度量下的一个球。:citet:`Amari.2016` 全面发展了这一几何视角，展示了最大似然和 EM 算法的两步（:numref:`sec_mdl-latent-em-elbo`）如何被理解为正交投影。

### Sinkhorn 散度与切片 Wasserstein 距离

要把最优传输距离变成高维小批量上的实用损失，会遇到两个障碍：计算成本和统计偏差。熵正则化（:numref:`subsec_mdl-sinkhorn`）解决了计算问题，却引入了一个微妙的偏差：分布到自身的正则化传输代价严格非零，因此训练去最小化它的模型倾向于收缩到比数据更窄的分布。:numref:`sec_mdl-test-functions-transport` 中习题 :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` 的 Sinkhorn 散度通过减去两个自传输代价的平均值来修正这一点。在这道习题之外，还有一个使它成为可靠训练目标的定理：在有界域上，以欧氏距离或其平方作为地面代价时，Sinkhorn 散度非负，当且仅当两个分布一致时等于零，并且当且仅当模型依分布收敛到数据时收敛到零 :cite:`Feydy.Sejourne.Vialard.ea.2019`。

*切片*（sliced）Wasserstein 距离则走了一条完全不同的路线。若把两个高维样本投影到一条一维直线上，最优传输就简化为对投影值排序（:numref:`sec_mdl-optimal-transport`）。在许多随机方向上平均这一维代价，就得到切片 Wasserstein 距离 :cite:`Bonneel.Rabin.Peyre.ea.2015`。高维中的麻烦在于：一个随机方向很难恰好对准两个分布真正存在差异的子空间。为绕开这一点，:citet:`Deshpande.Zhang.Schwing.2018` 训练一个判别器来提取有信息量的特征，并在学到的特征空间而非原始像素上计算切片 Wasserstein 距离。

### Wasserstein GAN 中的 Lipschitz 评论家

:numref:`sec_mdl-optimal-transport` 中的 Kantorovich–Rubinstein 对偶在 1-Lipschitz 函数上做优化，而普通神经网络开箱即用时并不满足这一约束。:numref:`sec_gan_objectives` 比较了施加该约束的三种主要方式（权重裁剪、谱归一化和梯度惩罚），而 :numref:`sec_gan_convergence` 则详细考察梯度惩罚。特别是，:citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` 的惩罚在真实样本与生成样本之间随机插值出的点上，把评论家的梯度范数推向 1，这反映了一个几何事实：最优评论家在连接配对点的传输射线上具有单位斜率（:numref:`sec_mdl-test-functions-transport` 的习题 :exref:`ex_mdl-test-functions-transport-optimal-critics`d）。

### Stein 变分梯度下降

从一个仅通过其得分函数 $s_Q$ 已知的分布 $Q$ 中抽样，通常需要运行一段漫长的随机游走（:numref:`sec_mdl-scores`）。在 :numref:`sec_mdl-ksd` 中我们见到，核 Stein 偏差度量了样本分布 $P$ 与这样一个模型 $Q$ 相距多远。Stein 变分梯度下降 :cite:`Liu.Wang.2016` 把这一偏差变成一个确定性算法，主动地把一组粒子朝 $Q$ 输运。从任意初始的、分布为 $P$ 的点云出发，每个粒子 $y$ 沿如下速度场小步移动：

$$
v(y) = \mathbb{E}_{x \sim P}\big[k(x, y)\, s_Q(x) + \nabla_x k(x, y)\big].
$$

期望中的两项扮演互补的角色。第一项是 $y$ 附近得分的核加权平均，它把粒子沿上坡方向推向概率密度更高的区域。第二项是一种排斥力，把 $y$ 从它的邻居处推开，接替了随机噪声在 Langevin 动力学中的角色；没有它，所有粒子都会塌缩到单个众数上。当归化到 :numref:`sec_mdl-ksd` 中再生核希尔伯特空间的单位球时，这一速度场正是 $D_{\textrm{KL}}(P\|Q)$ 的最陡下降方向，以速率 $\|v\| = \mathrm{KSD}(P, Q)$ 降低 KL 散度。值得注意的是，同一个 Stein 算子既充当拟合优度检验，又充当粒子输运规则。虽然粒子仍需许多小步，但更新是确定性的，而且粒子们相互配合地散开，这使得该方法非常适合只用几十个粒子来近似一个后验分布——例如原论文中一个小神经网络的权重。

## 互信息

### 逼近容量的编码

Shannon 的信道编码定理（:numref:`subsec_mdl-channel-capacity`）保证：在低于信道容量的每个速率上，可靠通信都是可能的，但他的证明依赖于需要指数时间解码的随机码本。弥合这一存在性定理与实用硬件之间的鸿沟花了几十年。低密度奇偶校验（LDPC）码通过在稀疏因子图上传递消息而高效解码，在实践中相当接近容量 :cite:`Richardson.Urbanke.2008`。极化码（Polar codes）:cite:`Arikan.2009` 更进一步：它们是第一个被证明能在对称二进制输入信道上达到容量的显式码族，编码与解码都能在块长 $n$ 下以 $O(n \log n)$ 次运算完成。现代 5G 无线标准把这两类码都派上了用场。

### 学习式有损压缩

在 :numref:`subsec_mdl-rate-distortion` 中，我们对高斯信源推导了精确的率失真曲线。对于自然照片，尚无已知闭式表达的率失真函数，因此任何学习式图像编解码器都代表该未知前沿之上某个实用的操作点。:citet:`Balle.Laparra.Simoncelli.2017` 联合训练三个组件：一个编码器、一个解码器，以及一个定义量化潜表示上已学习概率分布的*熵模型*。因为舍入几乎处处梯度为零，他们在训练期间用量加均匀噪声替代量化。其目标最小化 $R + \lambda D$，其中速率 $R$ 是潜变量在熵模型下的算术编码长度（:numref:`sec_mdl-coding-compression`），$D$ 是解码图像的重构失真；变化 $\lambda$ 通过选取斜率为 $-\lambda$ 的点，描绘出编解码器的率失真曲线。在后续工作中，:citet:`Balle.Minnen.Singh.ea.2018` 把熵模型条件化在一个更小的、称为*超先验*（hyperprior）的潜变量上，它捕捉图像复杂度的空间变化，在相同视觉质量下大幅降低比特率。

## 估计互信息

### 上界

:numref:`sec_mdl-mi-estimation` 中发展的每个变分估计量都是互信息的一个*下*界。当你的目标是最大化共享信息时这很有用，但它无法证明一个学到的表征对它本应丢弃的某个敏感或受保护属性只保留了*很少*的信息。得到一个真正的上界需要访问条件密度 $p(z \mid x)$，而随机编码器恰好提供了它。变分信息瓶颈（:numref:`subsec_mdl-variational-bottleneck`）就是这样一种上界，它使用固定的边缘近似 $r(z)$。对比对数比上界，即 CLUB :cite:`Cheng.Hao.Dai.ea.2020`，则彻底去掉了对 $r(z)$ 的需要：它在一个小批量的匹配对上平均 $\log p(z \mid x)$，再减去不匹配对上的平均值。当 $p(z \mid x)$ 是真实的编码器密度时，CLUB 在期望意义上是一个上界。然而在表征与受保护属性之间，没有可用的解析条件密度，所以必须就地拟合一个神经网络来替代它。于是这个上界仅在拟合出的条件分布在 KL 散度上更接近真实联合分布（而非各边缘的乘积）时才成立——而不先有那个我们本来就缺失的密度，这个条件根本无法验证。

### 界的偏差与方差

即便给定精确的最优评论家，变分界也面临一个尖锐的权衡：NWJ 平均无偏但方差很高，而 InfoNCE 方差低却封顶于 $\log N$（:numref:`subsec_mdl-exact-critics`）。:citet:`Poole.Oord.Alemi.ea.2019` 引入单个混合参数，在两个界之间平滑插值，让你沿这条权衡曲线随意调节。更糟的是，:citet:`Song.Ermon.2020b` 证明方差爆炸是根本性的，而非任一目标的产物：对 NWJ 界和 Donsker–Varadhan 界而言，估计量的方差随真实互信息指数增长，即使使用精确的评论家也一样。他们提出的修复办法是裁剪评论家的密度比，以引入偏差为代价驯服了方差。简言之，每种现成的补救办法都只是在方差与偏差之间搬运误差，而不是消灭它。

由于真实数据上的真值互信息很少已知，同一批作者提出了一些不需要已知答案的自洽性检验：一个可靠的估计量在把某个变量的确定函数附加到该变量上时应保持不变；当一对 $(X, Y)$ 被替换为它的两份独立副本时，它应翻倍。在他们评估的图像数据集上，这些标准估计量在这些基本测试上纷纷失败。作为一条实用的经验法则：对一个数值达到若干 nat 的互信息估计，永远要拿它与批大小的对数比一比；并且只有先在自己的数据上验证估计量通过了这些一致性检验，才能信任它。

### 噪声网络与瓶颈视角

:numref:`subsec_mdl-compression-debate` 中的压缩之争始于 :citet:`Tishby.Zaslavsky.2015` 提议把神经网络的每一层对照信息瓶颈前沿（:numref:`sec_mdl-information-bottleneck`）作图——该前沿跟踪给定 $I(X; Z)$ 时可达到的最大 $I(Y; Z)$。然而正如那一小节所示，这个想法碰到了一个数学障碍：在一个以连续输入为食的确定性网络中，$I(X; Z)$ 在形式上是无穷大，根本没有有限的压缩曲线可循。:citet:`Goldfeld.Berg.Greenewald.ea.2019` 通过向隐藏激活中注入小的高斯噪声使问题变得良定，从而让 $I(X; Z)$ 有限。在这个带噪模型下，$I(X; Z)$ 确实会在训练期间下降，作者们把这一下降追溯到几何聚类：同一类别的隐藏表征彼此拉近。他们认为，早期在确定性网络上用分箱法得到的互信息估计，其实一直捕捉到的正是这种聚类。

## 一般信息论资源

**书籍**

- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): 经典研究生参考书，从第一性原理出发发展熵、KL 散度（书中称为相对熵）、互信息及其链式法则，兼及信源编码、信道容量与率失真理论；配合 :numref:`sec_mdl-information_theory`、:numref:`sec_mdl-coding-compression` 与 :numref:`sec_mdl-mutual-information`。
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/): 可在线免费阅读；全书把信息论与机器学习交织在一起，其中关于符号码与流码（包括算术编码）的章节配合 :numref:`sec_mdl-coding-compression`。
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908): 面向统计与机器学习的现代研究生教材，其对 f-散度、变分表示与数据处理的处理配合 :numref:`sec_mdl-divergences-distances` 与 :numref:`sec_mdl-mutual-information`；由之成长起来的[MIT 6.441 讲义](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/)可免费获取。
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/): 涵盖面向数据科学的 Wasserstein 距离、熵正则化与 Sinkhorn 迭代，支撑 :numref:`sec_mdl-test-functions-transport` 的传输部分；全书也可在 [arXiv](https://arxiv.org/abs/1803.00567) 获取。
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): 通过两部分码与普适码把统计学习发展成数据压缩，扩展了 :numref:`subsec_mdl-mdl`；核心思想也呈现在一份[免费教程](https://arxiv.org/abs/math/0406077)中。

**课程、教程与软件**

- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/): 一门平易近人的课程，其公开的学生记录[讲义](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf)涵盖熵、前缀码与典型集，配合 :numref:`sec_mdl-information_theory` 与 :numref:`sec_mdl-coding-compression`。
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): 一篇直观的可视化导论，从码字长度一路讲到熵、交叉熵与互信息；配合 :numref:`sec_mdl-information_theory`、:numref:`sec_mdl-coding-compression` 与 :numref:`sec_mdl-mutual-information`。
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): 清晰地梳理了生成模型中 KL、Jensen--Shannon 与 Wasserstein 损失的对比，与 :numref:`sec_mdl-divergences-distances` 和 :numref:`sec_mdl-test-functions-transport` 相呼应。
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/): 一个开源 Python 库，为精确最优传输和熵正则化 Sinkhorn 迭代提供求解器，可用于在自己的数据集上计算 :numref:`sec_mdl-optimal-transport` 中的各种距离。
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): 一篇易读的教程，解释得分函数为何能避开归一化常数、得分匹配如何将它们拟合到数据（覆盖 :numref:`sec_mdl-scores`），然后进入采样与扩散模型。

**奠基论文**

- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668): 把算术编码器与语言模型的下一词预测概率配对，正是 :numref:`subsec_mdl-lm-compressor` 中演示的想法。
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709): 表明任何 f-散度都能通过其 Fenchel 共轭下界产生一个对抗训练目标，正如 :numref:`sec_mdl-f-gan-dual` 中推导的那样。
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html): 引入最大均值差异、其无偏双样本估计量，以及 :numref:`sec_mdl-ipm-mmd` 中由此得到的假设检验。
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875): 用 Wasserstein-1 距离替换 Jensen--Shannon 散度，使得即使两个支撑集不相交，梯度仍保有信息；配合 :numref:`sec_mdl-optimal-transport`。
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): 通过把对数密度的梯度与数据梯度的梯度相匹配、并用分部积分消去未知的数据得分来拟合非归一化模型，这正是 :numref:`sec_mdl-scores` 的两个关键步骤。
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html): 使用成对核计算，检验一个样本是否来自仅通过其得分已知的模型，如 :numref:`sec_mdl-ksd` 所呈现。
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057): 提出在保留关于 $Y$ 的信息的同时压缩 $X$ 的问题，即 :numref:`sec_mdl-information-bottleneck` 研究的框架。
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641): 从最近邻距离估计连续变量的互信息，即 :numref:`subsec_mdl-ksg` 的估计量，scikit-learn 的 [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) 正构建于其上。
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922): 把 Barber--Agakov、Donsker--Varadhan、NWJ 与 InfoNCE 界统一在同一个框架中，并分析它们的偏差--方差权衡，配合 :numref:`sec_mdl-mi-variational-bounds`。
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748): 为自监督表征学习引入 InfoNCE 损失，作为互信息的一个下界，如 :numref:`sec_mdl-infonce` 所发展。

[讨论](https://d2l.discourse.group/t/36867)
