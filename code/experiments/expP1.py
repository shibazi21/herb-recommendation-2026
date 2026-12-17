"""实验 P：症状对级别的条件频率（记录症状集合包含该对的所有处方），与 NB/先验比较。"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from expB1 import block_split
from fusion_rec import (N_HERB, bag_of_symptoms, f1_at5, load_dataset, multilabel, top5)

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold, nsym = y_va.sum(1), x_va.sum(1)
    p_h = y_tr.mean(0)

    cnt1 = x_tr.T @ y_tr
    n1 = x_tr.sum(0)
    logp = np.log((cnt1 + 0.1) / (n1[:, None] + 0.1 * N_HERB)).astype(np.float32)
    prior_all = x_va @ logp                       # n_va x 805 单症状先验

    pair_rows = defaultdict(list)
    for i in range(len(x_va)):
        syms = np.flatnonzero(x_va[i])
        if len(syms) == 2:
            pair_rows[tuple(syms)].append(i)
    print(f'两症状记录 {sum(len(v) for v in pair_rows.values())} 条，'
          f'不同症状对 {len(pair_rows)} 个', flush=True)

    m2 = nsym == 2
    print(f'两症状桶 n={m2.sum()}  单症状先验 {f1_at5(top5(prior_all[m2]), y_va[m2], gold[m2]):.4f}',
          flush=True)

    for lam in (0.5, 1, 2, 5, 10):
        sc = prior_all.copy()
        for (s1, s2), rows in pair_rows.items():
            mask = (x_tr[:, s1] > 0) & (x_tr[:, s2] > 0)
            n = int(mask.sum())
            if n == 0:
                continue
            c = y_tr[mask].sum(0)
            val = np.log((c + lam * p_h) / (n + lam) + 1e-12).astype(np.float32)
            sc[rows] = val[None, :]
        print(f'lam={lam}: 两症状桶 对级 {f1_at5(top5(sc[m2]), y_va[m2], gold[m2]):.4f}  '
              f'全部 {f1_at5(top5(sc), y_va, gold):.4f}', flush=True)


if __name__ == '__main__':
    main()