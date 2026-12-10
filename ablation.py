"""在统一 80/20 划分上做超参消融，结果写入 result/ablation.json。"""
import sys, json, time
from pathlib import Path
import numpy as np

sys.path.insert(0, r'D:\zy\WEB\herb_fusion')
from fusion_rec import (load_dataset, bag_of_symptoms, multilabel, split_ids, top5, f1_at5,
                        OneHiddenRanker, row_zscore)

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')
OUT = Path(r'D:\zy\WEB\herb_fusion\result')
ds = load_dataset(DATA)
tr, va = split_ids(sorted(ds.herbs), 0.2, 2026)
x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
gold = y_va.sum(1)
SEEDS = (7, 17, 27)

def run(hidden=512, dropout=0.1, epochs=40, tag=''):
    scores, each = [], []
    for seed in SEEDS:
        m = OneHiddenRanker(x_tr.shape[1], hidden, dropout, 3e-3, epochs, 256, seed)
        m.fit(x_tr, y_tr)
        s = m.score(x_va)
        each.append(round(f1_at5(top5(s), y_va, gold), 4))
        scores.append(row_zscore(s))
    ens = round(f1_at5(top5(np.mean(scores, 0)), y_va, gold), 5)
    print(f'{tag or "base"} hidden={hidden} drop={dropout} ep={epochs}: per_seed={each} ens={ens}', flush=True)
    return {'tag': tag or 'base', 'hidden': hidden, 'dropout': dropout, 'epochs': epochs,
            'per_seed': each, 'ensemble': ens}

results = []
t0 = time.time()
results.append(run(hidden=512, epochs=40, tag='本文默认'))
results.append(run(hidden=256, epochs=40, tag='隐层256'))
results.append(run(hidden=1024, epochs=40, tag='隐层1024'))
results.append(run(hidden=512, epochs=40, dropout=0.3, tag='dropout0.3'))
results.append(run(hidden=512, epochs=20, tag='训练20轮'))
results.append(run(hidden=512, epochs=60, tag='训练60轮'))
(OUT / 'ablation.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
print('耗时', round(time.time() - t0), 's')