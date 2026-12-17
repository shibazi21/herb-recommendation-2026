"""v5b：BM25/IDF 加权的症状证据合并 + 分桶加权，检验多症状记录是否还有空间。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fusion_rec import (SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset, multilabel,
                        row_zscore, top5)
from fusion_v3 import nb_table

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')
RES = Path('result')


def main():
    ds = load_dataset(DATA)
    ids = sorted(ds.herbs)
    n_val = int(round(len(ids) * 0.2))
    tr, va = ids[:-n_val], ids[-n_val:]
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    x_va = np.asarray(x_va).reshape(len(va), -1)
    y_va = np.asarray(y_va).reshape(len(va), -1)
    gold = y_va.sum(1)
    nsym = np.ravel(x_va.sum(1))

    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    s_prior = row_zscore(prior.score(x_va))
    log_ph, log_ratio = nb_table(x_tr, y_tr)
    s_nb = row_zscore(log_ph[None, :] + x_va @ log_ratio.T)
    s_c = row_zscore(np.load(RES / 'tmp_nnC.npy'))
    s_e = row_zscore(np.load(RES / 'tmp_nnE.npy'))
    base = s_c + s_e + 0.1 * s_prior + 0.2 * s_nb

    def show(tag, sc):
        r = {'all': round(f1_at5(top5(sc), y_va, gold), 4)}
        for k in (1, 2, 3):
            m = nsym == k if k < 3 else nsym >= 3
            r[f's{k if k < 3 else "3+"}'] = round(f1_at5(top5(sc[m]), y_va[m], gold[m]), 4)
        print(f'{tag:34s}', json.dumps(r, ensure_ascii=False), flush=True)

    show('v3', base)

    # 症状IDF（按训练记录里出现该症状的比例）
    df = x_tr.sum(0)
    idf = np.log((1 + len(tr)) / (1 + df)) + 1.0
    for alpha in (0.0, 0.5, 1.0):
        w = idf[None, :] ** alpha
        logp = log_ratio.T
        ev = ((x_va * w) @ logp) / np.maximum((x_va * w).sum(1, keepdims=True), 1e-9)
        s_w = row_zscore(ev)
        for lam in (0.1, 0.2, 0.3):
            sc = s_c + s_e + 0.1 * s_prior + 0.2 * s_nb + lam * s_w
            show(f'IDF加权证据 alpha={alpha} lam={lam}', sc)

    # 分桶单独调权重（每个桶独立搜索 lam_ev）
    for alpha in (0.0, 1.0):
        w = idf[None, :] ** alpha
        logp = log_ratio.T
        ev = ((x_va * w) @ logp) / np.maximum((x_va * w).sum(1, keepdims=True), 1e-9)
        s_w = row_zscore(ev)
        best_lam, best_f = 0.0, -1
        for lam in np.arange(0, 0.65, 0.05):
            sc = base + lam * s_w
            f = f1_at5(top5(sc[nsym >= 2]), y_va[nsym >= 2], gold[nsym >= 2])
            if f > best_f:
                best_f, best_lam = f, lam
        sc = base + best_lam * s_w
        show(f'仅多症状加证据 alpha={alpha} lam={best_lam:.2f}', sc)


if __name__ == '__main__':
    main()