"""实验 K3：分支 C 的训练超参数扫描（v3 里 epochs/lr/dropout 是沿用 v1 的，未在切块口径下重扫）。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from fusion_rec import (OneHiddenRanker, SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset,
                        multilabel, row_zscore, top5)
from fusion_v3 import nb_table

DATA = Path(r'C:\zy\WEB\Herb_Recommendation_2026\data')
RES = Path(r'C:\zy\WEB\herb_fusion\result')
SEEDS = (7, 17, 27)


def main():
    ds = load_dataset(DATA)
    ids = sorted(ds.herbs)
    n_val = int(round(len(ids) * 0.2))
    tr, va = ids[:-n_val], ids[-n_val:]
    x_tr = np.asarray(bag_of_symptoms(ds, tr)).reshape(len(tr), -1)
    x_va = np.asarray(bag_of_symptoms(ds, va)).reshape(len(va), -1)
    y_tr = np.asarray(multilabel(tr, ds.herbs)).reshape(len(tr), -1)
    y_va = np.asarray(multilabel(va, ds.herbs)).reshape(len(va), -1)
    gold = y_va.sum(1)

    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    s_prior = row_zscore(prior.score(x_va))
    lp, lr = nb_table(x_tr, y_tr)
    s_nb = row_zscore(lp[None, :] + x_va @ lr.T)
    s_e = row_zscore(np.load(RES / 'tmp_nnE.npy'))

    configs = [
        dict(tag='v3 原配置 e80 lr3e-3 d0.2', epochs=80, lr=3e-3, dropout=0.2, hidden=512),
        dict(tag='e120 lr1.5e-3 d0.2', epochs=120, lr=1.5e-3, dropout=0.2, hidden=512),
        dict(tag='e60 lr3e-3 d0.2 wd', epochs=60, lr=3e-3, dropout=0.2, hidden=512),
        dict(tag='e120 lr3e-3 d0.3', epochs=120, lr=3e-3, dropout=0.3, hidden=512),
    ]
    out = []
    for cfg in configs:
        t0 = time.time()
        parts = []
        for sd in SEEDS:
            m = OneHiddenRanker(x_tr.shape[1], d_hidden=cfg['hidden'], dropout=cfg['dropout'],
                                lr=cfg['lr'], epochs=cfg['epochs'], seed=sd)
            m.fit(x_tr, y_tr)
            parts.append(row_zscore(m.score(x_va)))
        s_c = np.mean(parts, 0)
        f_c = f1_at5(top5(s_c), y_va, gold)
        fuse = s_c + s_e + 0.1 * s_prior + 0.2 * s_nb
        f_f = f1_at5(top5(fuse), y_va, gold)
        print(f"{cfg['tag']:26s} 分支C={f_c:.4f}  融合={f_f:.4f}  ({time.time()-t0:.0f}s)",
              flush=True)
        out.append({'tag': cfg['tag'], 'cfg': cfg, 'c': round(float(f_c), 4),
                    'fuse': round(float(f_f), 4)})
    (RES / 'k3_sweep.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                       encoding='utf-8')


if __name__ == '__main__':
    main()