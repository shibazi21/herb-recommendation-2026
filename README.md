# 中药处方 Top-5 推荐：症状数路由与零样本 PMI

> WEB 搜索与推荐系统导论（C402005B）课程设计  
> 李春阳　26126128　|　指导教师：邬俊

给定一条处方的症状集合，从 805 味候选中药中推荐 5 味，评价指标为逐记录宏平均
F1@5。最终提交文件为 `submission_v13_qwenlast50.csv`。

## 最终成绩

- **课程平台最佳：0.192208，排名第 61，提升 10.29%**
- 相对官方基线 `0.17427` 提升 `0.017938`
- 最终 Qwen 语义融合的 80/20 单种子本地代理：**0.233715**
- v7 路由在 80/20、75/25 切块：**0.232804 / 0.229521**

平台共进行 5 次提交，关键迭代如下；平台保留历史最佳。

| 版本 | 核心改动 | 平台 F1@5 | 结论 |
| --- | --- | ---: | --- |
| v3 | 双网络 + 先验/NB | 0.189906 | 旧版最佳 |
| v5 | 支持度门控 | 0.188331 | 线上负迁移 |
| v6 | 症状数路由 + 5% PMI | 0.190385 | 方向正确 |
| v7 | 双学习率路由，无 PMI | 0.190563 | 路由继续提升 |
| v7 + 5% PMI | 5% Qwen-0.5B PMI | 0.190620 | 权重偏高 |
| v7 + 2% PMI | 2% Qwen-0.5B PMI | 0.191391 | 中间最佳 |
| v8-BCE | 额外 BCE 集成 | 0.190846 | 负迁移 |
| v9-1.5B | 1.5B PMI（5% / 3%） | 0.191181 | 未超最佳 |
| v10 | 单症状早停 | 0.191032 | 负迁移 |
| v11 | 多症状权重微调 | 0.191278 | 未超最佳 |
| v12 | Qwen 均值向量 30% | 0.191971 | 语义方向有效 |
| **v13** | **Qwen 最后 token 50%** | **0.192208** | **最终最佳** |
| v14 | 最后 token 扩到 12 头 | 0.192058 | 平台保留 v13 最佳 |

## 最终方法

### 1. 连续切块验证

训练 `user_id` 为 `0–27011`，测试为 `27012–33764`。随机划分会让相邻处方的近重复模式
泄漏到验证侧，因此只用连续切块：

- 80/20：训练 `0–21609`，验证 `21610–27011`（5,402 条）；
- 75/25：训练 `0–20258`，验证 `20259–27011`（6,753 条，更接近线上偏移）。

### 2. 特征与成员网络

每个成员共享两层 256 维 MLP：`Linear → BatchNorm → ReLU → Dropout(0.1)`，BCE 训练
15 轮。基础特征共 2,186 维：

- 症状 ID 嵌入 64 维的处方内均值；
- 课程提供的 512 维症状名 BGE 向量均值；
- 805 维 `cond = Σ P(h|s)`；
- 805 维对数药材频率 `pop`。

`Full` 再拼接 `maxp`、`minp`、各症状 Top-10 得票均值 `vote10` 和 10 维症状数独热；
`CMM` 只拼接 `maxp`、`minp` 和症状数独热。所有先验仅用训练集估计；训练及预测时把
130 味训练集未出现的药材屏蔽为负无穷。

### 3. 症状数路由

- **单症状**：6 个 `Base-E` 成员（学习率 `1e-3`，种子 `30001–30006`）的原始 logits 均值。
- **多症状**：先分别平均同类成员的原始 logits，再融合

```text
0.2 * Full(lr=5e-4, seeds 20001..20010)
+ 0.4 * Full(lr=1e-3, seeds 30001..30006)
+ 0.3 * CMM(lr=5e-4, seeds 20001..20006)
+ 0.1 * CMM(lr=1e-3, seeds 30001..30006)
```

路由避免单症状样本被多症状专家稀释，也避免多症状组合被单一模型平均掉。

### 4. 零样本 LLM-PMI

使用未微调的 `Qwen2.5-0.5B`，对 390 个症状与 805 味药材计算：

```text
PMI(s,h) = log P_Qwen(h | 症状=s) - log P_Qwen(h | 空症状)
```

查询分数取其症状 PMI 的均值，在有效药材内逐行标准化。最终打分为：

```text
Score_v7 = 0.98 * z(v7_route) + 0.02 * z(PMI)
```

消融显示：无 PMI 为 `0.190563`，2% PMI 为 `0.191391`，5% PMI 回落到
`0.190620`；小权重既能纠偏，又不会覆盖处方统计。

### 5. Qwen 最后 token 语义分类头

同一冻结 `Qwen2.5-0.5B` 还用于第二种表示：取提示
`症状：{症状}。推荐中药：` 的最后一个非 padding token 隐状态，拼接 390 维症状多热，
训练 6 个两层 512 维 GELU 分类头（种子 1–6，Dropout 0.3，30 轮）。最终融合为：

```text
Final = 0.5 * Score_v7 + 0.5 * z(Qwen_last_heads)
```

该语义视角把平台成绩从 `0.191391` 提升到 `0.192208`；扩容到 12 个头的版本为
`0.192058`，因此最终保留 6 头版本。

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── fusion_rec.py          # 数据读取、指标、Top-5 写入
│   ├── evaluate_cut.py        # 80/20 与 75/25 切块成员评估
│   ├── train_component.py     # 单个最终成员训练与测试 logits
│   ├── train_routed_v7.py     # 一键训练 v7 所有成员
│   ├── qwen_pmi.py            # Qwen2.5-0.5B 零样本 PMI 矩阵
│   ├── qwen_extract_last.py   # 提取 Qwen 最后 token 隐状态
│   ├── qwen_semantic_heads.py # 训练 6 个 Qwen 语义分类头
│   ├── make_submission_v7.py  # 路由 + 2% PMI + 50% Qwen 最终融合
│   ├── verify_submission.py   # 提交格式严格校验
│   ├── make_figures.py        # 报告插图
│   └── make_report.py         # 课程设计报告 DOCX
├── data/README.md             # 原始数据放置说明（CSV/NPZ 不入库）
├── figs/                      # 报告插图
├── result/
│   ├── holdout_metrics.json   # 两种切块的聚合指标
│   ├── platform_results.json  # 平台迭代记录
│   └── run_config.json        # 最终模型与种子配置
└── report/
    ├── 课程设计报告_中药处方推荐_最终版.docx
    └── 课程设计报告_中药处方推荐_最终版.pdf
```

## 复现

环境：Python 3.10+、支持 CUDA 的 PyTorch（RTX 5070 实测），其余见
`requirements.txt`。课程数据、BGE 向量与 Qwen 权重均不纳入版本库。

```bash
python -m pip install -r requirements.txt

# 0) 放置 data/*.csv、features/*.npz 与 models/qwen2.5-0.5b/

# 1) 训练 v7 全部 34 个神经成员，输出 outputs/test_logits/*_raw.npy
python code/train_routed_v7.py

# 2) 计算 Qwen2.5-0.5B 的 390×805 零样本 PMI
python code/qwen_pmi.py --model-dir models/qwen2.5-0.5b

# 3) 提取最后 token 隐状态并训练 6 个 Qwen 语义分类头
python code/qwen_extract_last.py --model-dir models/qwen2.5-0.5b
python code/qwen_semantic_heads.py

# 4) 生成最终提交（平台最佳文件 submission_v13_qwenlast50.csv）
python code/make_submission_v7.py --pmi-weight 0.02 --qwen-weight 0.5

# 5) 严格校验 6,753 条预测
python code/verify_submission.py

# 6) 生成报告插图与 DOCX（PDF 由 Word 导出）
python code/make_figures.py
python code/make_report.py
```

`outputs/`、`data/*.csv`、`features/*.npz`、`models/` 均已加入 `.gitignore`。
公开仓库不包含课程原始数据、模型权重与任何预测 CSV。

## 竞赛规则

预测文件 `submission_v13_qwenlast50.csv` 只用于课程平台提交，不放入 GitHub。
仓库仅公开代码、聚合指标、图表和课程设计报告，确保竞赛结果可复现且不共享预测文件。
