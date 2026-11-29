# 团队 slides 模板（LaTeX Beamer）

20 分钟展示的统一模板：16:9，moloch 主题（metropolis 的维护版），Fira Sans 字体。每人只改自己的 tex 文件，编译 `main.tex` 就得到完整的 slides。

## 结构

| 文件 | 内容 | 负责 |
| --- | --- | --- |
| `main.tex` | 标题页，按顺序引入三个部分，每部分自动生成分节页 | — |
| `theme.tex` | 主题、字体、配色，以及 `\muted{}`、`\placeholder{}` 两个命令。整体风格只在这里改 | — |
| `wyt.tex` | Part 1：开场与数据协议（0:00–7:00） | wyt |
| `baseline.tex` | Part 2：Baselines（7:00–13:00），已完成 | baseline |
| `personalization.tex` | Part 3：个性化模型、统一比较、相关工作与结论（13:00–20:00） | 个性化 |
| `figures/<部分>/` | 各部分的图，例如 `figures/baseline/`，引用时写 `\includegraphics{baseline/k_grid.pdf}` | 各自 |
| `scripts/` | 各部分讲稿，例如 `scripts/baseline_scripts.md`，每人一个文件 | 各自 |
| `figstyle.py` | 统一的 matplotlib 风格，颜色与 `theme.tex` 一致 | — |

`wyt.tex` 和 `personalization.tex` 目前只有一页灰色 TODO 框，加上自己的 frame 后删掉它即可。

`main.tex` 里还有两处需要填写：

- 标题页姓名：`\author{Name 1 \textperiodcentered{} Name 2 \textperiodcentered{} Name 3}`。如果想对 peer grading 匿名，改成 `\author{}`。
- 每部分标题页下方的一行灰色说明：`\section` 前面的 `\partsubtitle{...}`，不需要的话删掉这一行即可。每页 frame 上方可以写 `% 7:45 - 8:40` 这样的计划时间，方便核对总时长。

## 编译

TeX Live 2024 及以上，运行 `latexmk -pdf main.tex`。

## 约定

- 强调用 `\alert{...}`（蓝色），次要说明用 `\muted{...}`（灰色）。
- 代码用 `\begin{lstlisting} ... \end{lstlisting}`（Python 高亮已在 `theme.tex` 设好），所在 frame 要写成 `\begin{frame}[fragile]{标题}`。示例见 `baseline.tex` 的两页 Code。
- 表格用 `booktabs`（`\toprule` / `\midrule` / `\bottomrule`），不加竖线。
- 图用 `figstyle.py` 画，存成 PDF：半页宽 `figsize=(6, 3.2)`，整页宽 `(9.5, 3.2)`。颜色按蓝、橙、绿的顺序使用；要突出某一项时，它用蓝色，其余用 `MUTED` 灰色。
- 数字以 `baseline/outputs/`、`personalization/outputs/` 里的结果为准，与 notebook 一致。
