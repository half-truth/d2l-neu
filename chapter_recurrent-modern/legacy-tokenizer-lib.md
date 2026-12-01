# 旧版分词器兼容层（仅构建用，不列入目录）

<!--
本文件未列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为 notebook 渲染或执行：
`make lib`（`tools/build_lib.py`）只扫描其中的 `#@save` 块，
`gen_notebooks.py` 通过 `LIB_ONLY_FILES` 把它排除。

它保留两个方法，是 `seq2seq.md` 中已退役的英译法翻译器当年（2026-11-19，
那次 2026-11 改动切掉了翻译器）挂在 `d2l.BPETokenizer` 上的：
`tok['<pad>']` 把词法特殊符号映射为 id，`to_tokens` 把 id 映射回词串。
书中没有任何代码调用它们。它们被并入了 `BPETokenizer` 类块
（`d2l/_blocks/<fw>/BPETokenizer.py`），所有用到分词器或共享测试模型的
notebook 都依赖它，所以删掉它们会在没有任何代码改动的情况下让约 50 个
notebook（PyTorch 与 JAX，2026-11）标记为过期（docs/build-system.md §3.4）。
该单元与其原驻单元逐字节相同，照旧追加在每个章节之后，因此该块保持不变。
在全书下一次完整重跑时删除本文件。
-->

```{.python .input #seq2seq-vocab-shims}
%%tab pytorch, jax
@d2l.add_to_class(d2l.BPETokenizer)  #@save
def __getitem__(self, token):
    return self.specials[token]

@d2l.add_to_class(d2l.BPETokenizer)  #@save
def to_tokens(self, ids):
    return [self.decode([int(i)]) for i in ids]
```
