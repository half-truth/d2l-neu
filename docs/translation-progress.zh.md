# 中译工作进度（供环境重启后接续）

任务：把 d2l-neu 书稿（38 章）从英文逐章译成中文。源文件是各章 `chapter_*/xxx.md`；
**永远不要编辑 .qmd 或 _notebooks/**（自动生成）。

## 翻译方法（务必沿用）

- 只译正文、图注、表格、幻灯片、习题；代码、公式、cell ID、`:label:`/`:numref:`/`:cite:` 等逐字节保留。
- 译完每个文件用 `python3 tools/lint_source.py <file>` 校验。
- 提交号 = 章节号（`git commit -m "7"`），与 git add 分开单独执行（`git add ... && git commit` �式命令会被拒；push 单独跑）。前置章节用了提交号 `6`，与未来真正的 ch6 撞号已确认接受。
- 术语表：`docs/translation-glossary.zh.md`。
- 幻灯片 kicker `[Dive into Deep Learning · §N]{.kicker}` 保留原文；标题/要点译。
- 易错点：edit_file 常见"英文段+追加中文段"式重复（译完要 grep 残留英文并删英文原段）；上次在 alexnet/blocks 编辑时两次误删/误加过代码单元与空行，每次编辑后抽查上下文。

## 已完成（已推送）

- 前置：index.md 落地页、chapter_introduction、chapter_installation（提交 `6`）
- 第 1 章 preliminaries：7 文件（提交 `1`）
- 第 6 章 convolutional-neural-networks：7 文件（提交 `6`）
- 第 7 章 convolutional-modern：9 文件全部译完、lint 通过（提交 `7`，2026-12-01 推送）
- 第 8 章 recurrent-neural-networks：7 文件全部译完、lint 通过（提交 `8`，2026-12-01 推送）
- 第 9 章 optimization：13 文件全部译完、lint 通过（提交 `9`，2026-12-01 推送）
- 第 10 章 attention：9 文件全部译完、lint 通过（提交 `10`，2026-12-01 推送）
- 第 11 章 transformers：9 文件全部译完、lint 通过（提交 `11`，2026-12-01 推送；7 个文件由 subagent 并行翻译，kicker 统一补译）
- 第 12 章 recurrent-modern：11 文件全部译完、lint 通过（提交 `12`，2026-12-01 本地提交；atomcode/opencode 混合并行翻译，失败项均复核确认翻译成功）
- 第 13 章 computational-performance：11 文件全部译完、lint 通过（提交 `13`，2026-12-01 本地提交；multi-gpu-practice 幻灯片区曾遭结构性误删，已从 HEAD 提取重译并修复 tab 配对）
- 第 14 章 reinforcement-learning：10 文件全部译完、lint 通过（提交 `14`，2026-12-01 本地提交；exploration/value-iter 曾因 atomcode 中途死亡损坏，已从 HEAD 恢复重译并人工补完幻灯片区）
- 第 15 章 deep-reinforcement-learning：10 文件全部译完、lint 通过（提交 `15`；actor-critic/ppo/sac/model-based/offline-rl/regularized 于 2026-12-01 续补；opencode 免费额度耗尽后按 opencode→atomcode→subagent 优先级降级，regularized 幻灯片区由主 Agent 手工补译）
- 第 16 章 generative-adversarial-networks：10 文件全部译完、lint 通过（提交 `16`，2026-12-02；convergence-lib 注释块、regularized 类幻灯片区由主 Agent 手工补译，convergence/dcgan 残尾由 subagent 收尾）
- 第 17 章 diffusion-models：11 文件全部译完、lint 通过（提交 `17`，2026-12-02；opencode 多免费模型轮换 flint/hy4/iceman/nemotron，其中 nemotron 弄坏 image-diffusion 后从 HEAD 恢复由 subagent 重译）
- 第 18 章 lm-pretrained：8 文件全部译完、lint 通过（提交 `18`，2026-12-02；opencode 多模型轮换 + atomcode 重派，hf-models/eval-suites 曾遭回退与丢失 numref 已修复）
- 第 19 章 lm-encoders：8 文件全部译完、lint 通过（提交 `19`，2026-12-02；retrieval/rag/rag-failures/further-reading 由 subagent 完成，免费通道耗尽后降级）
- 第 20 章 lm-data：7 文件全部译完、lint 通过（提交 `20`，2026-12-02；crawl/quality-filtering/data-mixtures 由 subagent 完成；dedup/synthetic-data/tokenizers/index 由 subagent 重派完成——首批 3 个 agent 卡死 22 小时未动文件已停掉重派；tokenizers 分片格式表由主 Agent 补译；dedup 残留 1 行为引用的 WordPress 原文字符串，属合理保留）
- 第 21–31 章：**跳过**——main 上这些章全是骨架章节（只有标题 + 作者注释，无正文）；正文只在 upstream WIP 分支 ch21-lm-pretraining / ch22-lm-hardware 上（用户 2026-12-03 决定跳过，等上游写完）
- 第 32 章 computer-vision：14 文件全部译完、lint 通过（2026-12-03；atomcode 三批并行；anchor 代码块尾随空格、rcnn 标题由主 Agent 修复；提交被权限拦截待用户放行）

## 下一步：第 21 章 lm-pretraining（骨架章节）

后续按章节号 = 提交号推进（见下方章节顺序）。用户要求 subagent 每批最多 2–3 个并行（后放宽至 5，atomcode 与 opencode 免费额度轮换）。

## 后续章节（章节号 = 提交号，见任务列表）

8 recurrent-neural-networks → 9 optimization → 10 attention → 11 transformers →
12 recurrent-modern → 13 computational-performance → 14 reinforcement-learning →
15 deep-reinforcement-learning → 16 GANs → 17 diffusion-models → 18–31 lm-* →
32 computer-vision → 33–38 mdl-*（数学附录）。

## 其他上下文

- CLAUDE.md 保持不暂存（用户自己的改动，勿动）。
- 第 18/19 章部分文件已含中文，翻译前先核对。
- 用户要求：38 章在 git log 中可见 1–38 号提交；无 .md 源的章节跳过（不空提交）；不用子代理。
