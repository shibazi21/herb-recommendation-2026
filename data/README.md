# 数据与特征放置说明

课程原始数据与预计算向量不纳入 Git 仓库。运行前请将以下文件放入本目录：

```text
data/
├── items.csv
├── symptoms.csv
├── user_features.csv
├── train_interactions.csv
└── test.csv

features/
├── symptom_bge.npz
└── herb_bge.npz
```

- 5 个 CSV 来自课程提供的 `Herb_Recommendation_2026/data/`；
- 2 个 NPZ 来自课程提供的 `Herb_Recommendation_2026/features/`；
- 语言模型权重放在 `models/qwen2.5-0.5b/`，同样不提交到仓库。

`data/*.csv`、`features/*.npz`、`models/`、`outputs/` 均已写入 `.gitignore`。
