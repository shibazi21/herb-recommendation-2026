"""实验 B4：条件概率向全局频率收缩（P̃(h|s) = (c + λ·P(h)) / (n + λ)），看能否改善低计数症状。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from expB1 import block_split
from fusion_rec import (N_HERB, N_SYMPTOM, bag_of_symptoms, f1_at5, load_dataset, multilabel,
                        row_zscore, split_ids, top5)

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')


def shrunk_prior(x_tr, y_tr, x_q, lam, idf=True):
    cnt = x_tr.T @ y_tr                        # 390 x 805
    n_s = x_tr.sum(0)
    n_rec = x_tr.shape[0]
    p_h = y_tr.sum(0) / n_rec
    prob = (cnt + lam * p_h[None, :]) / (n_s[:, None] + lam)
    w = (np.log(1.0 + n_rec / np.maximum(n_s, 1.0)) if idf else np.ones(N_SYMPTOM))
    return x_q @ (np.log(prob + 1e-12) * w[:, None])


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold, nsym = y_va.sum(1), x_va.sum(1)
    m1 = nsym == 1

    best = (None, -1)
    for lam in (0.5, 1, 2, 5, 10, 20, 50):
        for idf in (True, False):
            sc = row_zscore(shrunk_prior(x_tr, y_tr, x_va, lam, idf))
            f = f1_at5(top5(sc), y_va, gold)
            f1_ = f1_at5(top5(sc[m1]), y_va[m1], gold[m1])
            print(f'lam={lam:<4} idf={idf}: 全部 {f:.4f}  单症状 {f1_:.4f}', flush=True)
            if f1_ > best[1]:
                best = ((lam, idf), f1_)
    print('单症状最优:', best, flush=True)

    # 与神经集成分数融合（若存在）
    p = Path('result/tmp_nnC.npy')
    if p.exists():
        s_nn = np.load(p)
        lam, idf = best[0]
        s_pri = row_zscore(shrunk_prior(x_tr, y_tr, x_va, lam, idf))
        for a in (0.2, 0.4, 0.6):
            print(f'nn + {a}*shrunk_prior -> '
                  f'{f1_at5(top5(s_nn + a * s_pri), y_va, gold):.4f}', flush=True)


if __name__ == '__main__':
    main()