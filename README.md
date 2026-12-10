# 中药处方 Top-5 推荐（Web 搜索与推荐系统导论 课程设计）

给定一条处方的症状集合，从 805 味候选中药中推荐 5 味，指标为按记录宏平均的 F1@5。

本文方案：**多热症状编码 + 单隐层非线性打分 + 多随机种子集成**。单模型参数约 0.42 M，
CPU 上 45 秒训练完成，5 种子集成 4 分钟；本地留出集 F1@5 = **0.2381**，
官方双塔基线同划分为 0.2145，热门 Top-5 为 0.1745。

## 1. 环境

```bash
python -m venv venv
venv\Scripts\activate            # Windows；Linux/macOS 用 source venv/bin/activate
pip install -r requirements.txt
```

只依赖 NumPy（推理与训练均为纯 NumPy 实现，无需 GPU）。
`compare.py` 需要官方基线仓库的 `torch` 环境，其余脚本不需要。

## 2. 数据

把竞赛提供的 `data/` 目录（`items.csv`、`symptoms.csv`、`user_features.csv`、
`train_interactions.csv`、`test.csv`）放到本目录下，或运行时用 `--data-dir` 指定：

```
herb_fusion/
├── data/                 # 竞赛数据（不随代码提交）
├── fusion_rec.py         # 主模型 + 训练/预测入口
├── compare.py            # 与热门 Top-5、统计先验、官方双塔基线的同口径对比
├── ablation.py           # 超参数与集成消融
├── build_summary.py      # 汇总实验数字到 result/summary.json
├── make_figs.py          # 生成报告插图
├── make_report.py        # 生成课程设计报告 DOCX
├── figs/                 # 插图
└── result/               # 提交文件与指标
```

## 3. 复现

```bash
# 生成提交文件（全量训练，5 个随机种子，约 4 分钟）
python fusion_rec.py --mode final --data-dir ../Herb_Recommendation_2026/data

# 本地 80/20 留出集评估（先验、集成、融合对比）
python fusion_rec.py --mode holdout --data-dir ../Herb_Recommendation_2026/data

# 消融实验（约 14 分钟）
python ablation.py
```

提交文件为 `result/submission.csv`，UTF-8 BOM，含表头 `user_id,item_ids`，
6,753 行，覆盖 `test.csv` 全部 user_id，每行 5 个互不相同的合法中药 ID。

## 4. 方法要点

1. 症状多热向量 `x ∈ {0,1}^390` → `Linear(390,512)` → ReLU → Dropout(0.1) → `Linear(512,805)`；
2. 损失 `BCEWithLogitsLoss`，Adam（lr=3e-3），batch 256，40 轮；
3. 推理时 5 个随机种子的打分做行内 z-score 标准化后平均，取 Top-5，同分按 ID 升序；
4. 指标性质：`F1@5 = 2h/(5+|G|)`，对单条记录 `|G|` 固定，故按概率取前 5 味即为期望 F1@5 最优，
   无需覆盖率/多样性重排。

## 5. 本地实验结果（5,402 条留出集，seed 2026）

| 方法 | F1@5 | 1 症状 | 2 症状 | ≥3 症状 |
| --- | --- | --- | --- | --- |
| 热门 Top-5 | 0.1745 | 0.1666 | 0.1960 | 0.1882 |
| 官方双塔基线 | 0.2145 | 0.2087 | 0.2331 | 0.2197 |
| 统计先验（无参数） | 0.2283 | 0.2221 | 0.2447 | 0.2394 |
| 本文模型（3 种子集成） | 0.2381 | 0.2219 | 0.2587 | 0.2969 |

无收益的尝试（详见 `result/summary.json` 与报告 4.4 节）：先验与神经分支线性融合、
BGE 症状语义平滑、药材共现图传播、列表式 softmax 损失、先验残差注入。

## 6. 说明

本地划分下官方双塔基线复现为 0.2145，README 给出的平台分数为 0.17427，
差异来自训练集规模与轮数设置，所有对比均在本地同一划分下完成。