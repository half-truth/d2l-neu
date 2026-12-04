# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Project Rules (d2l-neu)

> 本文件由 `~/.claude/CLAUDE.project-template.md` 于 2026-12-01 实例化（checklist 已按
> 模板核对全部通过，见文末记录）。原则性、语言无关的规则见 `~/.claude/CLAUDE.md`
> （自动全局加载，本文件无需重复）。

Rebuild of "Dive into Deep Learning" (d2l.ai) using Quarto.

**Building anything? Read `docs/build-guide.md` first**: mental model,
glossary and step-by-step recipes (render, refresh a notebook, library
changes, new sections, full rebuild, locks, PDFs, publishing, a failing
freshness gate). Reference: `docs/build-system.md` (store, freshness, targets,
pitfalls), `docs/notebook-scheduler.md` (execution), `docs/architecture.md`
(what each tool is).

Repository map: chapter sources live in `chapter_*/` (source `.md` files are
the single source of truth; `.qmd` and `_notebooks/` are regenerated); the
d2l library is `d2l/` (per-framework modules, `#@save`-exported functions);
notebook outputs are committed under `outputs/<fw>/…`; illustrative figures
are pre-generated SVGs in `img/`; tooling is `tools/` + `make/*.mk`.

---

<!-- STACK-SPECIFIC [instantiated 2026-12-01]: 原指令保留 -->
## 1. 固定基础设施

- **代码托管**：GitHub（本项目即 d2l.ai 的 Quarto 重建）。
- **部署/发布**：无 Vercel 类平台集成；发布走 `make deploy`（构建已提交
  store 后上传 Cloudflare R2 + 更新 Colab orphan 分支，见 `make/deploy.mk`）。
- **本地环境**：macOS / zsh / git；渲染路径仅需 Python 3.12+ 与 Quarto
  （`.venv-build`），无需 GPU、无需框架 venv。
- **开发语言**：Python 3.12+（书内容 + 构建工具链），Make ≥ 4.3（macOS 上
  为 `gmake`），Quarto + XeLaTeX + rsvg-convert（PDF/幻灯片路径）。

---

## 2. 应用层技术选型原则

- **稳健优先于新潮**：构建工具链已锁定（`uv.lock` + Makefile targets），
  沿用现状，不顺手换成"认为更好"的方案。
- **遵循既有选型**：四框架 venv 体系（`.venv-pytorch/-tensorflow/-jax/-mxnet`）
  + `.venv-build` + `.venv-lm` 是既定架构；PyTorch 与 JAX extras 互斥
  （CUDA 包冲突），不要试图合并。
- **趋势判断要现查**：涉及"当前哪个方案更主流/更稳"必须 web 搜索确认，
  不依赖可能过时的内部认知。
- **技术选型变更视为架构决策**：换框架/换构建后端等须走 ADR 流程（见
  `~/.claude/CLAUDE.md` 3.2），追加到本文件 `## Decision Log (ADR)` 区段。

---

<!-- STACK-SPECIFIC [instantiated 2026-12-01]: 本项目不使用数据库，本节按模板规则删除并在此注明 -->
（本节"数据库连接策略"不适用：d2l-neu 是文档/ notebook 构建项目，无数据库。
数据文件在 `data/`（`make clean` 保留、`make veryclean` 删除），经
`d2l.utils.DATA_HUB` 以 URL+哈希缓存。）

---

<!-- STACK-SPECIFIC [instantiated 2026-12-01]: 部署平台替换为 make deploy 发布流水线 -->
## 4. 发布与 Runtime 准则（make deploy）

- 发布 = `make deploy`（`make/deploy.mk`）：从已提交的 `outputs/` store 构建，
  上传 Cloudflare R2，并同步 Colab orphan 分支。**触发真实发布，必须先获得
  用户明确同意**（对应全局红线 10）。
- 纯净发布用 `make clean && make deploy`；deploy 自身会校验各子步骤并在
  失败时非零退出（`logs/deploy-*.log` 记录发布阶段）。
- 本地预览：`make html` 后 `python3 -m http.server 8000 -d _book`。
- 任何会触发 `make deploy` 或推送发布分支的操作，执行前必须单独征询确认。

---

<!-- STACK-SPECIFIC [instantiated 2026-12-01]: 验证命令替换为本书构建工具链 -->
## 5. 验证命令（对应 `~/.claude/CLAUDE.md` 3.3 "强验证器约束"）

- **改源 `.md` 后必跑**：`python3 tools/lint_source.py <files…>`（语法/引用/
  数学模式 tripwires；VS Code 保存时自动触发）。
- **改生成图 SVG 后必跑**：`python3 tools/lint_figures.py`。
- **改生成器后**：重跑 `make figures`（byte-idempotent），并**目视检查**
  PNG（`rsvg-convert` + montage 网格），不许凭读代码猜标签位置。
- **渲染级验证**：`make html`（任何主机）；改代码/库后按
  `docs/build-guide.md` §4.3/§4.4 刷新对应 notebook outputs 并 `make audit-outputs`。
- **PDF 级验证**（涉 LaTeX 改动时）：`make pdfs`。
- **上下文建图对应命令**：`make help`（targets 分散在 `make/*.mk`，
  `grep '^target:' Makefile` 找不到）；`grep -rn '^target:' make/` 列 target。
- 本项目无单元测试框架：**构建本身即验证器**；lint + render 通过才算完成。

---

<!-- STACK-SPECIFIC [instantiated 2026-12-01]: 权限清单替换为本书命令集 -->
## 6. 命令执行权限分级（具体清单）

- **绿灯（可自主执行）**：`ls`、`git status`、`git diff`、`git log`、
  `make html`、`make all-quick`、`make detect`、`make audit-outputs`、
  `tools/lint_source.py`、`tools/lint_figures.py`、`make figures`、
  `make venv-<fw>`（本地装环境）、`make kernels`。
- **黄灯（可执行，须提前在计划中说明并在完成后重点汇报）**：创建新文件/
  新章节、批量文件移动（章节重组）、`make refresh-stale` / 单 notebook
  刷新（会写 `_notebooks/` 与 `outputs/`）、`make rerun-locked`（重跑昂贵
  notebook，计算量大）。
- **红灯（执行前必须获得明确同意）**：`git commit`、`git push`（尤其
  `main`）、`make deploy`（真实发布）、新增依赖（改 `pyproject.toml` +
  `uv sync`）、任何改写历史/强推操作。

---

<!-- STACK-SPECIFIC [instantiated 2026-12-01]: 红线替换为本书技术栈对应项 -->
## 7. 技术栈具体红线

1. **依赖管理**：Python 只用 `uv`（`uv sync --extra <fw>` / `--extra build` /
   `--extra lm`），锁文件 `uv.lock`。禁止 `pip install` 污染 venv；依赖版本
   冲突立即停下汇报，禁止 `--force` 绕过。
2. **torch 版本锁**：`torch==2.11.0` / `torchvision==0.26.0`（pytorch 与 lm
   两个 extra 都改）；升 2.12 必须同步改 `pyproject.toml` **并**重采 store。
3. **MXNet wheel**：自定义 CUDA 13 wheel `2.0.0+cu133.bw.zombie.1` 已 pin；
   不要"顺手"换新 wheel（换 wheel = 重采全部 outputs）。
4. **密钥/凭证**：`make deploy` 的 R2/Colab 凭证在环境（不入库）；新增任何
   环境变量必须同步示例配置文件并提醒多环境同步。本项目无硬编码密钥容忍度。
5. **分支与生产发布**：push 到 `main` 不会自动部署（发布是显式 `make deploy`），
   但任何 push 仍需征得同意；发布一律先问。
6. **无数据库**：不存在 DDL/迁移场景；`data/` 是只读缓存（哈希校验），
   任何删除 `data/` 的操作只允许 `make veryclean` 且须确认。

---

<!-- STACK-SPECIFIC [instantiated 2026-12-01]: 工作流补充替换为本书验证闭环 -->
## 8. 标准工作流补充（对应 `~/.claude/CLAUDE.md` 第 6 条 Step 5）

- Step 5.1：改源文件 → `tools/lint_source.py`；改图 → `lint_figures.py` +
  重生成 + 目视。
- Step 5.2：涉渲染/LaTeX → `make html` / `make pdfs` 编译级验证。
- Step 5.3：失败进入最多 3 次自动修复循环，第 3 次仍失败停下汇报。
- Step 7.2：commit message 按全局语言分区表走英文，动词开头，仅描述本次
  原子变更（翻译工作流除外：commit message 为章节号，见下文）。

---

## Getting started

`make` means **GNU Make ≥ 4.3**; on macOS install it (`sudo port install
gmake`) and type `gmake`. Rendering needs no GPU and no framework venv.

```bash
./bootstrap.sh                          # once: git-lfs, .venv-build (Quarto), LFS images
make html                               # render the book from the committed outputs/
python3 -m http.server 8000 -d _book    # preview at http://localhost:8000/
```

| You want to… | Command | Needs | Guide |
|---|---|---|---|
| Render the HTML book | `make html` | any host | §4.1 |
| Render everything, no execution | `make all-quick` | any host (+TeX) | §3 |
| PDFs / part PDFs / slides | `make pdfs` / `make pdf-parts` / `make slides` | any host (+TeX) | §4.9 |
| PowerPoint / Beamer decks only | `make slides-pptx` / `make slides-beamer` (part of `make slides`) | any host (+TeX for Beamer) | `docs/slides.md` |
| Refresh one notebook's outputs | `rm -f _notebooks/<fw>/<ch>/<f>.executed && make _notebooks/<fw>/<ch>/<f>.executed`, then `python3 tools/capture_outputs.py --frameworks <fw> <ch>/<f>.md` | that venv; GPU for GPU notebooks | §4.3 |
| After a `#@save` change | `make lib notebooks && make audit-outputs`, then `make refresh-stale` | GPU box | §4.4 |
| Why does `make html` say stale? | `make audit-outputs` | any host | §4.12 |
| Full pipeline | `ulimit -u 8000; make all`, then `make capture-outputs` if `0 failed` | GPU box, 2.5–3 h | §4.7 |
| Re-run a locked notebook | `make rerun-locked FILES=...`, then `make capture-outputs FILES=... UNLOCK=1` | its hardware | §4.8 |
| Publish | `make deploy` | credentials | §4.11 |
| Staging book (new LM part) | `make html PROFILE=staging`, `make upload-r2 PROFILE=staging` | any host | §4.16 |
| Resource plan | `make detect` | any host | — |

Venvs: one per framework (`.venv-pytorch`, `-tensorflow`, `-jax`, `-mxnet`,
via `make venv-<fw>`) plus `.venv-build`, and `.venv-lm` (`make venv-lm`) for
the Language Models part: `chapter_lm-*` notebooks execute there (PyTorch +
Transformers 5.22.2, OpenAI, accelerate; no other venv carries these) but stay
`pytorch` for stamps, `outputs/` and freshness (build-system §6.4.2). **torch
is pinned to 2.11.0 / torchvision 0.26.0** in both the `pytorch` and `lm`
extras, the version the store was captured under; moving to 2.12 means
bumping both in `pyproject.toml` **and** re-capturing the store. VS Code:
`make kernels` once, then the `.vscode-extension/` "Edit Framework View"
command (see `.vscode-extension/README.md`).

Targets are split across `make/*.mk` (`render`, `store`, `notebooks`, `venvs`,
`figures`, `universities`, `deploy`, …), so `grep '^target:' Makefile` finds
nothing — use `make help` or `grep -rn '^target:' make/`. Lint/format is not a
make target: run `python3 tools/lint_source.py <file.md>` on changed sources
and `python3 tools/lint_figures.py` on generated figure SVGs. Agent skills live
in `.claude/skills/` (`mdl-figure`, `figure-style-audit`).

## Rules

Each rule's reason and details are in `docs/build-guide.md` §5.

- Source `.md` files are the source of truth. **Never edit `.qmd` files** or
  anything under `_notebooks/`; they are regenerated.
- Use `make` targets (they log to `logs/`), not manual venv invocations.
- Notebook execution goes through the scheduler (`make run-all-notebooks`,
  `make run-notebooks-<fw>`, `make refresh-stale`, or
  `tools/notebook_scheduler.py --files`). **Never add an outer `make -j`**;
  the scheduler owns concurrency (`docs/notebook-scheduler.md`).
- **`make all` does not capture.** The book shows new outputs only after
  `make capture-outputs` and a commit of `outputs/`.
- **Capture only after a run that ended `0 failed`**, and only the frameworks
  you executed: capture copies whatever generated notebook it is given.
- Never wrap `make html` in `-j`, and never run it next to PDF or slide
  renders or notebook runs in the same tree (`docs/build-system.md` §6.8).
- Raise `ulimit -u 8000` before a full-concurrency run
  (`docs/build-system.md` §13).
- Never edit or reuse a cell ID; never edit source `.md` files during a
  notebook run.
- **Locked notebooks** (`<!-- execution: locked; ... -->`) are never executed
  by a build; only `make rerun-locked` runs them (`docs/build-system.md` §3.7).
- `make clean` keeps `data/`; `make veryclean` also deletes it.
- A `#@save` change can stale notebooks in other chapters and frameworks; the
  audit names them (`docs/build-system.md` §3.4).

## Source conventions (post-slides-refactor)

- Every Python code fence carries a stable `#<id>`. IDs are assigned
  by `tools/add_cell_ids.py` (idempotent) and **never change** once
  written, even on section rename or cell move.
- Untagged Python cells = "all frameworks". `#@tab all` and `%%tab all`
  are dropped from the corpus (`tools/strip_tab_all.py`).
- Slides live in `<!-- slides -->` sections at end-of-file as
  `::: {.slide ...}` divs with `@<id>` (or `@<id>@<fw>`) placeholders
  pointing to code cells. Inline `[**…**]` markers no longer exist.
  Name other sections by label, never number: `§{sec_x}` → "§9.3", `§{num:sec_x}` → "9.3" (gen_slides fails on an unknown label; `docs/slides.md`). Diagram cards (`diagrams/*.mjs`) use `${sec('sec_x')}` / `${num('sec_x')}` from `diagrams/sections.mjs`, never a literal "§N.M" (`diagrams/README.md`).
- Slide rendering uses `eval: false`; outputs come from
  `tools/inject_outputs.py slides`, matched by cell ID against the committed
  `outputs/<fw>/...` store. Slides need no GPU.

## Content authoring (how to write a chapter)

Conventions for writing/revising chapter `.md` content. Model the density and
shape on the **preliminaries** and **linear-neural-networks** chapters.

- **Framework coverage policy (2026-07-17, per Alex):** the Basics part
  (ch. 1–8) and the math appendix carry all four frameworks; the **Advanced
  part (ch. 9–17) carries PyTorch and JAX only**. New or rewritten Advanced
  content must not add TensorFlow/MXNet tabs, and existing TF/MXNet material
  there is slated for removal as chapters are touched. Per-chapter framework
  subsets are already supported by the pipeline (the RL chapter ships
  PyTorch-only: coverage follows per-cell tabs, and `outputs/` simply has no
  tf/mxnet trees for it).
- **Code teaches; it does not draw.** Every notebook code cell must *compute or
  demonstrate* something the prose discusses (fit a model, decompose a matrix,
  verify an identity, classify data). Code whose only purpose is to draw an
  illustrative figure does NOT belong in the notebook — it is a wall of
  matplotlib plumbing that teaches nothing. Keep teaching code compact and
  elegant.
- **Illustrative figures are pre-generated, never drawn inline.** Conceptual /
  schematic / illustrative figures are produced by committed matplotlib
  generators → `img/mdl-<chapter>-<id>.svg` and included as
  `![caption](../img/<id>.svg)` + `:label:`fig_…`` with **no drawing code** in
  the notebook — exactly like the slide SVGs. The shared house style lives in
  `tools/gen_mdl_figures.py` (also the Linear Algebra figures); each other
  chapter has `tools/gen_mdl_<chapter>_figures.py` that imports it. To change a
  figure, edit its generator and run `make figures` (byte-idempotent); commit
  the `.svg`. Use the **`mdl-figure`** skill to add one and **`figure-style-audit`**
  to check a chapter. (Data plots that *teach* a computed result, e.g. a loss
  curve, may stay as a short `d2l.plot(...)` cell.)
- **One figure style per chapter.** Use a single consistent look (the
  generator's shared style). Do not mix hand-drawn SVGs, inline matplotlib, and
  generated plots in the same chapter — reproduce stragglers in the chosen style.
- **Figure house style — the checklist every generated figure must pass.**
  These rules are distilled from repeated review feedback; apply them to *every
  panel of *every* figure:
  1. **Black coordinate axes and text labels.** Pass `color="black"` to
     `axis_cross(...)`; recolor any grey `axhline`/`axvline` that acts as a
     coordinate axis, and any grey *annotation text*, to black. This is about
     axes and labels only — leave data curves, contours, and light reference
     shapes (unit circles, faint grids) in their palette colours.
  2. **Legible, consistent fonts.** In-figure math/labels ~13–16 pt; never leave
     text tiny relative to the rest of the figure; match sizes within a figure.
  3. **No text↔line intersections.** A label must not sit on a curve, arrowhead,
     grid line, axis, or another label. Offset it *outward* from the thing it
     names — radially past an ellipse-axis tip (the eigenvectors are the axes, so
     radial is the true outward normal), or into the empty wedge where the shape
     has narrowed; put a white `bbox` behind labels that fall over scatter/bars/
     grids. This is the #1 recurring defect and you **cannot** get it right by
     reading the code — see the render-and-review loop below.
  4. **No dead whitespace.** Tighten `lim` so the content roughly fills the panel.
  5. **Balanced pairs.** Paired/rowed panels must render at the same height. Same
     scene → identical `lim`. Different scenes (e.g. a matrix mapping a square to
     a tall sheared region) → keep equal aspect and either the same window *size*
     (both square) or set `gridspec` `width_ratios` to match the `lim` spans so
     the *scale* is shared. If the image genuinely won't fit at shared scale,
     zoom the panel out to show it whole (not-to-scale is fine — the caption can
     say so) rather than cropping off part of it.
  6. **No redundant supercaptions.** Drop `ax.set_title`/`suptitle` when the book
     caption already carries it (the "(a) …/(b) …" kind). *Keep* titles that are
     functional and absent from the caption: a left→right process sequence
     ("(1) input → (2) after Σ"), or per-panel quantitative labels ("rank 5,
     err 0.08", "κ ≈ 2.7").
  7. **3-D frames.** Keep matplotlib's default box + shaded panes; only blacken
     the axis lines (hide the numeric ticks if noisy). Do not replace the box
     with bare quiver arrows.
- **ALWAYS render and visually inspect a figure before declaring it done — never
  guess at label positions.** After editing a generator, regenerate and *look*:

  ```bash
  .venv-pytorch/bin/python tools/gen_mdl_<chapter>_figures.py   # writes img/mdl-<prefix>-*.svg
  /opt/local/bin/rsvg-convert -z 2 img/mdl-<prefix>-<id>.svg -o /tmp/f.png   # then open /tmp/f.png
  ```

  Fix, regenerate, re-inspect until clean; when overcorrecting a position, look
  again rather than assuming. For a whole chapter, tile the PNGs into grids
  (`/opt/local/bin/montage *.png -tile 3x -geometry 460x340 -label '%f' grid.png`)
  and scan them. Generators are **byte-idempotent** — the shared `save()` fixes
  `svg.hashsalt` and nulls the SVG date — so never add timestamps or unseeded
  `random`; a second run must produce identical SVGs.
- **One imports cell.** Import each library exactly once, in a single
  per-framework imports cell near the top; never re-import inside later cells.
  Prefer d2l helpers (`d2l.plot`, `d2l.plt`, `d2l.set_figsize`, …) over raw
  matplotlib.
- **Hierarchical structure.** Group content into **3–5 top-level `##`
  sections**, each with `###` (and occasional `####`) subsections — not a long
  flat run of `##` headings.
- **Proofs, intuition-first.** Foundations chapters favour short, *elegant*
  proofs (`**Proposition.**` / `**Proof.**` … `$\blacksquare$`) over assertion,
  led by a picture or intuition.
- **Experimental results in prose: quote only the precision that survives
  re-execution.** Notebook training runs are re-captured regularly, and
  seed-level accuracy fluctuates by a few tenths of a point. Prose, tables,
  and slides must therefore never quote per-seed last-digit values
  ("90.21 ± 0.34"), per-framework orderings that flip within noise, or exact
  timing ratios. Round to the stability the store actually has (≈½ point for
  10-epoch Fashion-MNIST runs), prefer ranges and qualitative statements
  ("both about 92%", "roughly 2× faster"), and never build a *conclusion* on
  a difference smaller than the run-to-run noise. Single seeded runs per
  framework, not multi-seed sweeps — the compute belongs to readers.
- **References use labels, never hardcoded numbers.** Always `:numref:`/
  `:ref:` against a `:label:`; chapter renumbering is routine (it has
  happened twice) and hardcoded "Chapter 7"/"§5.4" strings silently rot.
  Slide-cover kickers (`[Dive into Deep Learning · §N.M]{.kicker}`) are
  rewritten automatically by `gen_slides.py` from `CHAPTER_NUMBERING`.
- **Gotchas.** Multi-line display equations: put `$$` alone on its own opening
  and closing lines with `:eqlabel:` on the next line, or the label fails to
  attach (`tools/lint_source.py` reports this as an error). Image captions may hold one level of balanced brackets (`$E[R]$`,
  `$[a,b]$`), but never an unbalanced `]` or nested `[[…]]` — the figure's
  `:label:` then detaches and prints as literal `{#fig-…}` text; write matrices
  in captions with `\begin{smallmatrix}…\end{smallmatrix}`.
  **A closing `$` must not be followed by a digit** — pandoc's "don't make
  `$5 … $10` math" rule means `$x$2` won't close, mangling the math and breaking
  the PDF (`\symcal allowed only in math mode`); keep the digit inside the span
  or use `\text{…}` (e.g. `$\mathcal F=\{\text{1-Lipschitz}\}$`). For a
  parenthesized small matrix write `\left(\begin{smallmatrix}…\right)` (renders
  in HTML; pandoc emits the `psmallmatrix` the PDF preamble's `mathtools`
  defines). These are PDF-build tripwires — see `docs/build-system.md` §6.6.

## Translation (zh) workflow

The Chinese translation is an ongoing, process-heavy task: resume from
`docs/translation-progress.zh.md` (per-chapter checkboxes, next chapter) using
`docs/translation-glossary.zh.md` for terms. Translate prose, captions, tables
and slides only — code, formulas, cell IDs and `:label:`/`:numref:`/`:cite:`
stay byte-identical; slide kickers stay English. Lint every file, then run
`git add <files>` and `git commit -m "<chapter number>"` as **separate**
commands (the message is just the chapter number, no `docs:`/`style:` prefix),
push separately. The agent directs and supervises; the actual translation work
goes to the free CLIs `atomcode` (`--provider atomgit --model AtomGit-glm5.3-flash`)
or `opencode run --model opencode/deepseek-v4.1-flash-free`, at most 3 tasks
in parallel. Afterwards grep for residual English paragraphs: `edit_file`-style
appending can leave the original in place next to the translation.

## Landing-page university adopters

The "Adopted at universities worldwide" grid on the landing page is data-driven.

- **Single source of truth:** `tools/universities.json` — one entry per
  institution with `slug`, `name`, `country`, `logo` (filename in
  `static/landing/universities/`, or `null` if no logo yet), and an
  `evidence` list of `{url, year, course, instructor}` (course and instructor
  optional) pointing at a course/syllabus page that cites d2l.ai or
  the Zhang/Lipton/Li/Smola textbook. An entry with `"evidence": []` and an
  `evidence_note` is a real adopter whose link died; it is shown unlinked.
- **Evidence of record is in this repo:** `docs/university_courses_instructors.json`
  (and the `.md` rendering `docs/university-courses-and-instructors.md`) hold the
  ledger (course, instructor, snippet, source per adoption). The old external
  `/home/smola/d2l/data/uni_evidence/` directory no longer exists. To add a new
  adoption, add it to the ledger and to `tools/universities.json`.

Pipeline (chained by `make universities`):

  1. Legacy, only if `UNI_EVIDENCE_DIR` exists (default
     `/home/smola/d2l/data/uni_evidence`): `_consolidate.py` builds a TSV and
     `tools/build_universities_json.py` merges it with the on-disk logo set;
     both are skipped with a note when the directory is absent. That merge
     preserves `logo` filenames already present.
  3. `tools/download_logos.py` — fetches missing logos via Wikipedia
     REST `page/summary`. Saves `universities.json` after every download
     so it resumes safely after rate limits or interruptions. A skip
     list lives in `tools/_logo_skip.txt` for cases the API can't help
     with — those need a manually-placed logo file in
     `static/landing/universities/<slug>.svg|png` and a re-run.
  4. `tools/render_logo_grid.py` — replaces the block between
     `<!-- @universities-begin -->` / `<!-- @universities-end -->`
     in `index.md`. Each entry becomes
     `<a href="course_url"><img></a>` when its top evidence URL is
     non-weak (the d2l.ai homepage and paywalled aggregators like
     Studocu / CourseHero / Scribd are filtered out as link targets).
     `index.qmd` is regenerated from `index.md` by `d2l_preprocess.py`.

To add a single adoption, edit `tools/universities.json` directly, drop a logo into
`static/landing/universities/`, and run `tools/render_logo_grid.py`.

`make universities-rebuild` deletes `tools/universities.json` and rebuilds it
from the legacy evidence directory; it now refuses to run (and deletes nothing)
when that directory is missing.

## VS Code workflow

- `make kernels` registers `d2l-pytorch / d2l-tensorflow / d2l-jax /
  d2l-mxnet` ipykernels. Notebook metadata.kernelspec.name points
  here so VS Code auto-selects the right interpreter.
- Workspace extension at `.vscode-extension/`: hosts the sync daemon
  (round-trips notebook saves to source via `tools/sync_back.py`),
  command palette, status bar.
- Lint changed source `.md` files before committing:
  `python3 tools/lint_source.py <files…>` (VS Code surfaces it in
  the problems pane on save; figure SVGs have a separate
  `tools/lint_figures.py`).
- `tools/watch_slides.py --fw <fw> --file <chapter/file.md>` drives
  the live slide preview.

## Environment

- Python 3.12+, XeLaTeX + rsvg-convert (PDF only). Quarto is declared as
  a `build` extra (`uv sync --extra build` populates `.venv-build/bin/quarto`).
- NVIDIA driver **590.48+** (CUDA 13.x driver line; backward-compatible
  with the CUDA 11.7/12.x pip toolkits the framework venvs install).
- GPU count and GPU slot counts are auto-detected from
  `nvidia-smi` (one scheduler slot per 7.5 GiB of each card: 24 GB GPU → 3,
  16 GB GPU → 2; `make detect`). Override with `GPU_SLOTS_PER=2,2,2,2
  CPU_SLOTS=...` on the make command line.
- The custom MXNet wheel has native OpenCV 4.6 runtime dependencies. On
  Ubuntu 24.04 install `libopencv-core406t64 libopencv-imgproc406t64
  libopencv-imgcodecs406t64`; `tools/check_runtime_deps.py mxnet` verifies
  these before MXNet notebooks execute.
- UV venvs per framework: `.venv-pytorch`, `.venv-jax`, etc., plus
  `.venv-lm` (the `lm` extra, for `chapter_lm-*`) and `.venv-build` for Quarto.
- PyTorch and JAX extras are mutually exclusive (conflicting CUDA packages)
- Per-framework GPU support (driver 590 / CUDA 13.1 floor):
  - **pytorch**: native via the `pytorch-cu128` index (torch 2.7+);
    SASS for sm_100/sm_120 included.
  - **jax**: native via `jax[cuda12]>=0.10`; XLA JIT targets the
    detected device.
  - **tensorflow**: TF 2.21 ships SASS through `sm_89` plus
    `compute_90` PTX; on Blackwell the first use of each op
    JIT-compiles from PTX (slower cold start, then cached).
  - **mxnet**: custom MXNet 2.0 CUDA 13 wheel, pinned in `pyproject.toml` to
    `2.0.0+cu133.bw.zombie.1` (GitHub release `mxnet-2.0.0.zombie.1`; it
    replaced `…20260529.3`). This build **ships `sm_89`
    kernels and runs on the RTX 4090** — the earlier
    `cudaErrorNoKernelImageForDevice` (error 209) is **resolved**; all MXNet GPU
    notebooks execute. One caveat: MXNet image-dataset notebooks spawn many
    DataLoader threads, so `tools/detect_resources.py` caps concurrent MXNet
    jobs (`MXNET_GPU_SLOTS`) from the open-file and process ulimits (8 on the
    4×4090 box at `ulimit -u` 4096; override with `MXNET_GPU_SLOTS=N`) —
    otherwise a starved worker misreports a missing-OpenCV error. See `docs/mxnet-runtime-diagnostics.md`
    (2026-06-06) and `docs/build-system.md` §6.5/§6.6.

## Current status

- **torch pinned to 2.11.0 / torchvision 0.26.0** (the committed store's
  capture version). Freshness provenance keys on the *public* version (build
  tag stripped) and the `verify-fresh` gate is host-capability-aware, so the
  store is a portable baseline: a CPU/Apple-Silicon machine renders the whole
  book and re-runs only the CPU notebooks it touches. See `docs/build-system.md`
  §3.1/§3.3a.
- **Two books, one tree (2026-12-02, per Alex):** the **release** profile
  (default; d2l.ai, PDFs, `make deploy`, translations, `en-*` tags) puts the
  first-edition *NLP: Pretraining* (18) and *NLP: Applications* (19) in the
  Language Models slot (part page `chapter_language-models/index.md` says
  so), then Image Models 20, math 21–26, Tools 27, Attic 28–30. The
  **staging** profile (`make html PROFILE=staging`, uploaded to d2l.smola.org)
  has the new Language Models part and the numbering described below.
  `_quarto.yml` holds both TOC variants between `# @profile` markers
  (`tools/book_profile.py` toggles them; commit only the release state);
  `STAGING_NUMBERING` is the literal map, `RELEASE_NUMBERING` is derived.
  Text outside the LM part that cites it uses `when-profile="staging"`
  spans. Library, notebooks, store and audit cover both books.
  `docs/build-system.md` §4.1a, `docs/build-guide.md` §4.16.
- **Part structure (2026-07-17 restructure, per Alex; staging numbering):** front matter
  (introduction is unnumbered) | **Basics** = ch. 1–8 (preliminaries through
  Sequence Models) | **Advanced** = 9 Optimization, 10 Attention, 11
  Transformers, 12 State Space Models (formerly "Gated and Linear
  Recurrence"), 13 Computational Performance (rebuilt 2026-07-20:
  roofline/regimes method, hardware, compilation, memory/precision, from-
  scratch + practical multi-GPU, transformer case study; PyTorch+JAX only),
  14 RL, 15 Deep RL (the RL chapter was split in two, 2026-07), 16 GANs
  (rebuilt 2026-08: closed-form objectives, relativistic/R3GAN, gradient
  penalties, six sections; PyTorch+JAX only), 17 Diffusion Models
  (eight sections plus further reading; it cites the math appendix's
  ch. 38 Dynamics for the long derivations) | **Language Models** = 18–31 (14 skeleton chapters
  `chapter_lm-*`, generated 2026-11 from the plan in
  `docs/llm/language_models_part_plan.md`: each file holds its title, label
  and the plan entry as a hidden author brief) | **Image Models** (formerly
  "Computer Vision") = 32 | math appendix 33–38 | Tools 39 | **Attic** =
  40 GP, 41 HPO, 42 RecSys (GP leads the Attic: it is the
  Bayesian-optimization background HPO builds on). The two NLP
  Pretraining/Applications chapters were deleted on 2026-11-14 (PR #188):
  ch. 19 (`chapter_lm-encoders`) replaces them (on staging; the release
  book restored them on 2026-12-02, see above), and their `seq2seq.md` moved
  to ch. 12 as §12.2 with its labels (kept mainly for history; the ch. 12
  pass will likely cut most of it). The Attic moved to the very end, after Tools, on
  2026-11-11; the PDFs number every chapter as the HTML does (no appendix
  lettering), on one 7×10 in, 10pt page (`gen_pdf.py`), and `make pdf-parts`
  cuts per-part PyTorch PDFs from the full book (`docs/build-system.md`
  §6.6a/b). Title shortenings ("Computation",
  "Modern Convnets", "Sequence Models", singular "Multilayer Perceptron")
  are deliberate: inside a single "Basics" part the long framework-y titles
  were redundant, and ch. 12's rename marks the book's pivot to the
  linear-recurrence/SSM view. The preface still describes the old three-part
  plan and needs a
  full rewrite (deferred, per Alex). **Invariant (per profile):** `CHAPTER_NUMBERING`
  dict order must equal `_quarto.yml` chapter order — `gen_pdf.py` emits
  the PDF book in dict order and `fix_latex.py` pairs tex `\chapter`s
  against it positionally; a mismatch silently misnumbers the PDF (see
  `docs/build-system.md` §4.1).
- The **"Mathematics for Deep Learning"** part (branch
  `math-for-deep-learning-appendix`) is now the **default math appendix**: a
  single part of 6 numbered chapters under `chapter_mdl-*` — **33** Linear
  Algebra, **34** Calculus, **35** Optimization, **36** Probability & Statistical
  Learning, **37** Information Theory, **38** Dynamics (seven sections since
  the 2026-11 split of ODEs and solvers into §38.1 Ordinary Differential
  Equations and §38.2 Numerical Solvers; Tools for Deep Learning is now **39**) — with `mdl-`-prefixed labels. All six chapters are now fully
  written; the appendix gained two new sections (`mdl-adaptive-stochastic-methods`
  = §35.4, `mdl-concentration-generalization` = §36.7) and the probability
  chapter was reordered (naive Bayes moved to the end, §36.9). The branch `math-appendix-polish` carries a
  full review-driven quality pass over all six chapters with pytorch-only
  recaptured outputs; the tf/jax/mxnet stores for the edited files still need
  re-execution on the GPU box.
  The legacy `chapter_appendix-mathematics-for-deep-learning/` has been
  **retired** — removed from `_quarto.yml` + `CHAPTER_NUMBERING` and its source
  + committed outputs deleted. Numbering lives in `CHAPTER_NUMBERING`
  (`tools/d2l_preprocess.py`); a file absent from it renders unnumbered — see
  `docs/build-system.md` §4.1.
- **Fresh all-framework green run (2026-06-06)** on the 4×RTX 4090 box with the
  `…20260529.3` MXNet wheel: `make clean && make all` executes all four
  frameworks with **0 notebook failures** (the previously-failing MXNet GPU/image
  and error-209 notebooks all pass), the freshness gate is clean, and **all 4
  PDFs build** (~46 MB each). `multiple-gpus*` refreshed in that run.
- **PDFs build green** via `make pdfs` (and `make all`). Several
  pandoc/LaTeX/Quarto pitfalls were fixed to get here — see `docs/build-system.md`
  §6.6 (mathtools preamble, the `$`-before-digit math rule, stale `img/outputs`
  PDFs, and the now-tracked `static/d2l-preamble.tex`).
- ~192 HTML pages (plus the math part), 4 PDFs, ~261 slide decks, d2l library —
  zero errors.
- Full `make all` takes ~3 hours. No CI yet: building is the manual `make all`
  (or `make clean && make all` for a pristine run); it now completes green with
  no manual fix-ups.

### d2l-en source fixes applied (in ../d2l-en, not committed there)
- matplotlib: removed deprecated `use_line_collection` from stem() calls
- gymnasium: `import gym` → `import gymnasium as gym`, removed `env.seed()`
- syne_tune: updated PythonBackend import path
- pandas 3.0: `select_dtypes(include='number')` instead of `dtypes!='object'`
- wikitext-2: updated DATA_HUB URL and hash in bert-dataset.md

## Maintenance of this file

When project structure, build/test commands, architecture boundaries,
development conventions, or other facts documented here change, update this
file in the same change. Replace stale statements with current facts instead
of appending a history of each change. Keep detailed incident reports,
benchmark tables, experimental transcripts, and completed migration stories
in linked docs (e.g. `docs/build-history.md`,
`docs/mxnet-runtime-diagnostics.md`) — read those only when relevant. Keep
current rules, commands and boundaries here; never truncate active rules to
meet a size target. `GEMINI.md` (Gemini sessions, must stay < 24,000 bytes)
repeats a subset of these gates — keep the two consistent when a shared rule
changes.

## Decision Log (ADR)
（记录项目内的非显而易见技术决策；只能追加，不得修改或删除既有条目。
每条遵循以下格式，**单条不超过 10 行**，禁止粘贴代码块或长段叙事；
若决策产生了新的项目级规则，规则条目同步追加到 `## Appended Rules` 区段。）

### YYYY-MM-DD - 决策标题
- **背景**：为什么需要决策（1-2 句）
- **决策**：选了什么、放弃了什么
- **后果**：带来的约束/技术债/后续注意点（1-2 句）

## Appended Rules
（以下为本项目运行中新增的规则，按时间顺序追加；只能追加，不得修改或删除既有条目）

> 实例化完成于 2026-12-01（checklist 已按 ~/.claude/CLAUDE.project-template.md
> 核对全部通过）：标题改为 "Project Rules (d2l-neu)"；§1 基础设施 = GitHub +
> make deploy 发布 + macOS/zsh + Python 3.12/Make/Quarto；§3 数据库不适用
> （文档构建项目，已注明）；§4 部署平台替换为 make deploy（R2 + Colab）；
> §5 验证命令 = lint_source/lint_figures + make html/pdfs（构建即验证器，
> 无单测框架）；§6 权限分级按本书命令集实例化；§7 红线替换为 uv/torch pin/
> MXNet wheel/发布审批；§8 工作流补充按本书验证闭环；模板区段骨架全部保留，
> STACK-SPECIFIC 注释按格式更新未删除；Decision Log 与 Appended Rules 区段
> 为新建（此前不存在），既有条目无（无从保留）。原 CLAUDE.md 的全部操作规则
> 与约定（Getting started/Rules/Source conventions/Content authoring/
> Translation/Universities/VS Code/Environment/Current status/Maintenance）
> 原样保留，仅重组到模板结构中。

### 2026-12-03 - Agent 与 atomcode/opencode 的分工
- **规则**：translation 等批量文本任务，agent 负责拆解任务、调度并监督 atomcode/opencode CLI 完成具体工作；atomcode/opencode 每日免费 token 用完之后，agent 自己继续工作。
- **执行约束**：并发上限 3 个 CLI 任务；每批完成后必须独立验证（lint_source 退出 0、代码块与 `git show HEAD:<file>` 逐字节一致、残留英文扫描），CLI 常"假完成"（exit 0 但文件未动）。
