"""实验 B2：在切块验证集上筛选神经分支配置，并测试与先验/NB 的多模型融合。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from fusion_rec import (N_HERB, N_SYMPTOM, OneHiddenRanker, SymptomHerbPrior, bag_of_symptoms,
                        f1_at5, load_dataset, multilabel, row_zscore, top5)
from expB1 import block_split

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')


def nb_scores(x_tr, y_tr, x_q):
    cnt = x_tr.T @ y_tr
    n_h = y_tr.sum(0)
    n_rec = len(x_tr)
    p_h = (n_h + 0.5) / (n_rec + 0.5)
    p_s_h = (cnt.T + 0.3) / (n_h[:, None] + 0.3 * N_SYMPTOM)
    loglik = np.log(p_s_h) - np.log((x_tr.sum(0) + 0.3) / (n_rec + 0.3 * N_SYMPTOM))[None, :]
    return row_zscore(np.log(p_h)[None, :] + x_q @ loglik.T)


def train_ens(x_tr, y_tr, x_va, seeds=(7, 17), **kw):
    out = []
    for sd in seeds:
        m = OneHiddenRanker(x_tr.shape[1], seed=sd, **kw).fit(x_tr, y_tr)
        out.append(row_zscore(m.score(x_va)))
    return np.mean(out, 0)


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)

    s_prior = row_zscore(SymptomHerbPrior(0.1, True).fit(x_tr, y_tr).score(x_va))
    s_nb = nb_scores(x_tr, y_tr, x_va)
    print(f'prior {f1_at5(top5(s_prior), y_va, gold):.4f}  nb {f1_at5(top5(s_nb), y_va, gold):.4f}',
          flush=True)

    cfgs = {
        'A h512 e40 d0.1': dict(d_hidden=512, dropout=0.1, epochs=40),
        'B h1024 e40 d0.1': dict(d_hidden=1024, dropout=0.1, epochs=40),
        'C h512 e80 d0.2': dict(d_hidden=512, dropout=0.2, epochs=80),
        'D h1024 e60 d0.2': dict(d_hidden=1024, dropout=0.2, epochs=60),
    }
    scores = {}
    for tag, kw in cfgs.items():
        t0 = time.time()
        sc = train_ens(x_tr, y_tr, x_va, **kw)
        f = f1_at5(top5(sc), y_va, gold)
        scores[tag] = sc
        blends = {lam: f1_at5(top5(sc + lam * s_prior), y_va, gold) for lam in (0.2, 0.4)}
        blends_nb = {lam: f1_at5(top5(sc + lam * s_nb), y_va, gold) for lam in (0.2, 0.4)}
        print(f'{tag}: F1={f:.4f}  +prior {blends}  +nb {blends_nb}  ({time.time()-t0:.0f}s)',
              flush=True)

    np.save('result/tmp_nn_scores.npy', scores['D h1024 e60 d0.2'])
    best = max(scores.items(), key=lambda kv: f1_at5(top5(kv[1]), y_va, gold))
    print('最佳单配置:', best[0], flush=True)

    # 三模型融合
    cand = best[1]
    for a in (0.2, 0.4, 0.6):
        for b in (0.0, 0.2, 0.4):
            f = f1_at5(top5(cand + a * s_prior + b * s_nb), y_va, gold)
            print(f'nn + {a}*prior + {b}*nb -> {f:.4f}', flush=True)


if __name__ == '__main__':
    main()