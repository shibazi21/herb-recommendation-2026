# 数据放置说明

本仓库**不包含**竞赛数据与预测文件，按课程要求由使用者自行放置、不对外分发。

把课程提供的 `data/` 目录放到仓库根目录下，使结构为：

```
final_v3/
├── data/
│   ├── items.csv                 # 805 味中药：item_id, herb_name
│   ├── symptoms.csv              # 390 个症状：symptom_id, symptom_name
│   ├── user_features.csv         # 33,765 条处方：user_id, symptom_ids
│   ├── train_interactions.csv     # 175,943 条正交互：user_id, item_id
│   └── test.csv                  # 6,753 条待预测：user_id, symptom_ids
├── code/
└── ...
```

或运行时指定路径：

```bash
python code/fusion_v3.py --mode holdout --data-dir /path/to/data
```

## 数据事实（影响评测口径，务必先读）

* `user_id` 0–27011 为训练、27012–33764 为测试，**连续整块切分**，不是随机抽样；
* 相邻编号处方的药材集合 Jaccard 平均 0.135，随机配对仅 0.038；
* 症状数：训练 1 条 71.3% / 2 条 18.1% / ≥3 条 10.6%；测试 1 条 65.6% / 2 条 20.6% / ≥3 条 13.8%；
* 平均处方长度 |G| ≈ 6.5，单条记录 F1@5 的上界为 2·5/(5+|G|) ≈ 0.86。

因此本地验证必须用 `expB1.block_split`（训练 0–21609、验证 21610–27011），
随机划分会让指标虚高约 28%，并诱导出在测试端完全失效的方法。
