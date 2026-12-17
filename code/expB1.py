"""实验 B1：按真实划分方式（按编号切块）重新评估各打分器。

真实数据：train = user_id 0..27011，test = 27012..33764（连续块，不是随机抽样）。
因此本地验证也必须切块：用 0..21609 训练、21610..27011 验证，否则相邻编号会泄漏。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fusion_rec import (N_HERB, N_SYMPTOM, OneHiddenRanker, SymptomHerbPrior, bag_of_symptoms,
                        f1_at5, load_dataset, multilabel, row_zscore, top5)
from struct_fusion import set_freq

DATA = Path(__file__).resolve().parent.parent / 'data'


def block_split(ids, ratio=0.2):
    ids = sorted(ids)
    n_val = int(round(len(ids) * ratio))
    return ids[:-n_val], ids[-n_val:]


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)
    print(f'block split: train {len(tr)} ({tr[0]}..{tr[-1]})  val {len(va)} ({va[0]}..{va[-1]})')
    print(f'val avg|G| {gold.mean():.2f}', flush=True)

    res = {}
    res['popularity'] = f1_at5(top5(np.tile(y_tr.sum(0), (len(va), 1))), y_va, gold)

    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    s_prior = row_zscore(prior.score(x_va))
    res['prior'] = f1_at5(top5(s_prior), y_va, gold)

    cnt = x_tr.T @ y_tr
    n_h = y_tr.sum(0)
    n_rec = len(tr)
    p_h = (n_h + 0.5) / (n_rec + 0.5)
    p_s_h = (cnt.T + 0.3) / (n_h[:, None] + 0.3 * N_SYMPTOM)
    loglik = np.log(p_s_h) - np.log((x_tr.sum(0) + 0.3) / (n_rec + 0.3 * N_SYMPTOM))[None, :]
    s_nb = np.log(p_h)[None, :] + x_va @ loglik.T
    res['nb'] = f1_at5(top5(s_nb), y_va, gold)

    s_set = row_zscore(set_freq(tr, x_tr, y_tr, x_va))
    res['set'] = f1_at5(top5(s_set), y_va, gold)
    for lam in (0.1, 0.2, 0.3, 0.5):
        res[f'prior+{lam}set'] = f1_at5(top5(s_prior + lam * s_set), y_va, gold)
    for lam in (0.2, 0.5):
        res[f'nb+{lam}set'] = f1_at5(top5(row_zscore(s_nb) + lam * s_set), y_va, gold)

    # 神经分支（2 个种子）
    sc = []
    for sd in (7, 17):
        m = OneHiddenRanker(x_tr.shape[1], d_hidden=512, dropout=0.1, lr=3e-3, epochs=40, seed=sd)
        m.fit(x_tr, y_tr)
        sc.append(row_zscore(m.score(x_va)))
    s_nn = np.mean(sc, 0)
    res['neural2'] = f1_at5(top5(s_nn), y_va, gold)
    for lam in (0.2, 0.5, 1.0):
        res[f'neural+{lam}set'] = f1_at5(top5(s_nn + lam * s_set), y_va, gold)
        res[f'neural+{lam}prior'] = f1_at5(top5(s_nn + lam * s_prior), y_va, gold)

    print(json.dumps({k: round(v, 4) for k, v in res.items()}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()