# 梯度惩罚与收敛：内核启动管线（仅用于构建，未列入目录）

<!--
本文件未列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为 notebook 渲染或执行：
`make lib`（`tools/build_lib.py`）只扫描其中的 `#@save` 块，
`gen_notebooks.py` 通过 `LIB_ONLY_FILES` 把它排除（它被追加在编号章节之后，
不在前面：导入时没有任何代码使用它）。它承载 `cuda_graphed`，即
:numref:`subsec_gan_25_gaussians` 中 `train_grid` 用来执行训练步的 CUDA 图重放。
对应小节用一句话解释了它：这些小网络的每一步都会启动几百个短内核，从 Python
逐个下发它们比实际运行它们还要耗时（:numref:`subsec_comp-overhead`）。在非 CUDA
设备上该步骤按 eager 方式运行，因此该 notebook 也能在无 GPU 的机器上运行。

该代码块在 2026-11 的质量整理中从 PyTorch 单元
`convergence-mode-coverage-on-25-gaussians-3` 移到这里
（code-guide 第 1 节：脚手架只写一次，写在库里，否则就不写）。该块标记为
`%%tab pytorch`；模块级 import 会并入 `_preamble` 分片，并移动全书中每个
notebook 的新鲜度指纹。
-->

<!-- 不渲染；它决定 docstring 的 "Defined in" 后缀（小节标签：
`build_lib.py` 只读取 `sec_*` 标签）。 -->
:label:`sec_gan_convergence`

```{.python .input #convergence-lib-cuda-graphed}
%%tab pytorch
#@save
def cuda_graphed(step, device, warmup=3):
    """Return a function that calls step(). On a CUDA device it runs step()
    eagerly for warmup calls on a side stream, then records one call as a
    CUDA graph and replays it for every later call; elsewhere it calls step()
    directly. Replay reuses the recorded memory addresses, so the optimizers
    must keep their state and learning rate on the device (capturable=True,
    learning rate as a tensor)."""
    if torch.device(device).type != 'cuda':
        return step
    graph, calls = torch.cuda.CUDAGraph(), 0
    def run():
        nonlocal calls
        calls += 1
        if calls <= warmup:      # allocates optimizer state and workspaces
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                step()
            torch.cuda.current_stream().wait_stream(side)
            return
        if calls == warmup + 1:  # recording launches nothing
            with torch.cuda.graph(graph):
                step()
        graph.replay()
    return run
```
