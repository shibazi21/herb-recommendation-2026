"""诊断：验证块与训练块的距离（漂移）对指标的影响。

比较两种划分：
  A 相邻：train 0..21609 / val 21610..27011
  B 间隔：train 0..18000 / val 24000..27011（中间空 6000 条）
若 B 明显低于 A，说明数据沿 user_id 存在漂移，线上下滑（0.81 系数）即由此而来。
"""
from pathlib import Path

import numpy as np

from fusion_rec import (SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset, multilabel,
                        row_zscore, top5)
from fusion_v3 import nb_table

D = Path(r'C:\zy\WEB\Herb_Recommendation_2026\data')
ds = load_dataset(D)
ids = sorted(ds.herbs)
print('记录数', len(ids), 'user_id', min(ids), max(ids), flush=True)


def evaluate(tr, va, tag):
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)
    pop = y_tr.mean(0)
    f_pop = f1_at5(top5(np.tile(pop, (len(va), 1))), y_va, gold)
    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    f_pr = f1_at5(top5(prior.score(x_va)), y_va, gold)
    lp, lr = nb_table(x_tr, y_tr)
    s_nb = row_zscore(lp[None, :] + x_va @ lr.T)
    f_nb = f1_at5(top5(s_nb), y_va, gold)
    # 药物边缘分布差异（训练 vs 验证）
    q_tr, q_va = y_tr.mean(0), y_va.mean(0)
    l1 = np.abs(q_tr - q_va).sum() / 2
    print(f'{tag:26s} n_tr={len(tr):5d} n_va={len(va):5d} '
          f'热门={f_pop:.4f} 先验={f_pr:.4f} 朴素贝叶斯={f_nb:.4f} '
          f'药物分布 L1 距离={l1:.3f}', flush=True)
    return f_pr, f_nb


evaluate([i for i in ids if i <= 21609], [i for i in ids if 21610 <= i <= 27011], 'A 相邻（现协议）')
evaluate([i for i in ids if i <= 18000], [i for i in ids if 24000 <= i <= 27011], 'B 间隔 6000')
evaluate([i for i in ids if i <= 18000], [i for i in ids if 18001 <= i <= 21012], 'C 相邻（同规模对照）')
evaluate([i for i in ids if i <= 15000], [i for i in ids if 21000 <= i <= 24011], 'D 间隔 6000（另一处）')
