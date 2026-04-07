# 数据挖掘A：推荐系统应用实践（MovieLens 100K）

本项目是《数据挖掘A》（08306150）课程的“推荐系统应用实践”作业脚手架。

## 老师要求（摘录/整理）

- **数据来源**：电影评分数据（本目录已包含 `ml-100k/`）。
- **算法**：先做用户/电影数据的基本统计分析与可视化；至少对比 **2 种类型**推荐算法（如协同过滤、矩阵分解、图神经网络等），并做**参数的系统分析**。
- **评价**：选择合适评价指标；从**用户**与**用户群**等不同层次分析对结果的影响。
- **结论与思考**：1）总结主要结果；2）讨论数据预处理/图构建/算法等处理方式对结论的影响。
- **提交**：PPT + 代码 + 报告 PDF；邮件名：`课程报告-学号**-姓名-（三个附件）`；发送至 `bingbignwang@shu.edu.cn`。

更详细的整理见：
- `docs/teacher_task.md`
- `docs/report_format.md`

## 项目结构

推荐的工作流：Notebook 做探索与作图，`src/` 放可复用代码，`scripts/` 放可复现的命令行实验脚本。

```
.
├── ml-100k/                 # 原始数据（MovieLens 100K）
├── src/recsys/              # 可复用代码：读数据/切分/指标等
├── scripts/                 # 可复现脚本（产出到 outputs/）
├── notebooks/               # EDA/实验 Notebook
├── docs/                    # 作业要求与报告格式整理
├── data/{interim,processed}/# 中间/处理后的数据（不提交到 git）
├── outputs/                 # 实验输出（不提交到 git）
└── reports/figures/         # 图表输出（不提交到 git）
```

## 环境（venv）

创建虚拟环境：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

可选：安装为可编辑包（便于在 Notebook / scripts 中 import）：

```bash
python -m pip install -e .
```

快速检查数据与基础统计：

```bash
source .venv/bin/activate
python scripts/print_dataset_stats.py
```
