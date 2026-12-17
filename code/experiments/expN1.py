"""实验 N：处方-药材主题模型（NMF）作为平滑层，估计 P(h|S) = Σ_k P(k|S)·P(h|k)。"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import NMF

from expB1 import block_split
from fusion_rec import (N_HERB, SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset,
                        multilabel, row_zscore, top5)

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold, nsym = y_va.sum(1), x_va.sum(1)
    m1 = nsym == 1

    s_prior = row_zscore(SymptomHerbPrior(0.1, True).fit(x_tr, y_tr).score(x_va))
    print(f'prior {f1_at5(top5(s_prior), y_va, gold):.4f} '
          f'(单症状 {f1_at5(top5(s_prior[m1]), y_va[m1], gold[m1]):.4f})', flush=True)

    for k in (32, 64, 128):
        t0 = time.time()
        nmf = NMF(n_components=k, init='nndsvd', max_iter=200, random_state=0)
        W = nmf.fit_transform(y_tr)                     # n x k
        H = nmf.components_                             # k x 805
        # 症状 → 主题分布 P(k|s)
        T = x_tr.T @ W                                  # 390 x k
        T = T / (T.sum(1, keepdims=True) + 1e-9)
        # 主题 → 药物分布 P(h|k)
        Ph = H / (H.sum(1, keepdims=True) + 1e-9)
        # 记录：主题权重 = Σ_s P(k|s)，再乘 P(h|k)
        v = x_va @ T                                    # n x k
        v = v / (v.sum(1, keepdims=True) + 1e-9)
        score = np.log(v @ Ph + 1e-12)
        z = row_zscore(score)
        print(f'k={k}: 主题模型 {f1_at5(top5(z), y_va, gold):.4f} '
              f'(单症状 {f1_at5(top5(z[m1]), y_va[m1], gold[m1]):.4f})  {time.time()-t0:.0f}s',
              flush=True)
        for lam in (0.2, 0.5, 1.0):
            f = f1_at5(top5(s_prior + lam * z), y_va, gold)
            print(f'   prior+{lam}*nmf -> {f:.4f}', flush=True)


if __name__ == '__main__':
    main()