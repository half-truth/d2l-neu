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

## 进行中：第 7 章 convolutional-modern（9 文件，约 10,600 行）

- [x] index.md（lint 通过）
- [x] alexnet.md（lint 通过；含 `cosine_warmup` 调度，全章复用）
- [~] blocks.md：正文、记分板、小结、习题、大部分幻灯片已译；**剩尾部几张幻灯片**（Stem–Body–Head 蓝图、训练对比表、Concept Check、Summary 幻灯片，约在文件 1210–1300 行）
- [ ] batch-norm.md（1304 行）
- [ ] resnet.md（1579 行）
- [ ] efficient-convnets.md（1656 行）
- [ ] training-recipes.md（1344 行）
- [ ] convnext.md（1207 行）
- [ ] cnn-design.md（1160 行）

完成后：`python3 tools/lint_source.py chapter_convolutional-modern/*.md` 全过 →
`git add chapter_convolutional-modern/*.md`（单独命令）→ `git commit -m "7"` → `git push`。

## 后续章节（章节号 = 提交号，见任务列表）

8 recurrent-neural-networks → 9 optimization → 10 attention → 11 transformers →
12 recurrent-modern → 13 computational-performance → 14 reinforcement-learning →
15 deep-reinforcement-learning → 16 GANs → 17 diffusion-models → 18–31 lm-* →
32 computer-vision → 33–38 mdl-*（数学附录）。

## 其他上下文

- CLAUDE.md 保持不暂存（用户自己的改动，勿动）。
- 第 18/19 章部分文件已含中文，翻译前先核对。
- 用户要求：38 章在 git log 中可见 1–38 号提交；无 .md 源的章节跳过（不空提交）；不用子代理。
