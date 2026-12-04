# 超参数基类（仅供构建，不列入目录）

<!--
本文件未列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为 notebook 渲染或
执行：`make lib`（`tools/build_lib.py`）只扫描其中的 `#@save` 代码块，
`gen_notebooks.py` 则通过 `LIB_ONLY_FILES` 将其排除。它位于
`LIB_ONLY_EARLY_FILES` 中，因此该类会在编号章节之前生成：:numref:`sec_oo-design`
中的 `Module`、`DataModule`、`Trainer` 和 `SGD` 在导入时继承自
`d2l.HyperParameters`。本书不展示这个类（评审意见 OO-2：不要展示一个
只为被替换而存在的桩代码）。它唯一的方法 `save_hyperparameters` 在
`chapter_appendix-tools-for-deep-learning/utils.md` 中讲授并以
`@d2l.add_to_class(d2l.HyperParameters)` 保存，`build_lib.py` 会将其合并
到这个类体中。
-->

<!-- 不渲染；它设置类 docstring 的 "Defined in" 后缀。 -->
:label:`sec_utils`

```{.python .input}
class HyperParameters:  #@save
    """The base class of hyperparameters."""
```
