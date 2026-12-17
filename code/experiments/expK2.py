"""实验 K2：按测试集症状数分布重加权融合权重。

测试集多症状记录占比高于验证集（单症状 65.6% vs 69.1%，4+ 症状 5.4% vs 4.3%），
而神经分支的优势集中在多症状桶。若按测试分布给各桶加权，最优权重可能与
"整体验证集最优"不同，从而在真实测试集上多拿一点分。
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from fusion_rec import (SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset, multilabel,
                        row_zscore, top5)
from fusion_v3 import nb_table

DATA = Path(r'C:\zy\WEB\Herb_Recommendation_2026\data')
RES = Path(r'C:\zy\WEB\herb_fusion\result')


def bucket(nsym):
    b = np.where(nsym == 1, 0, np.where(nsym == 2, 1, np.where(nsym == 3, 2, 3)))
    return b


def main():
    ds = load_dataset(DATA)
    ids = sorted(ds.herbs)
    n_val = int(round(len(ids) * 0.2))
    tr, va = ids[:-n_val], ids[-n_val:]
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va = np.asarray(bag_of_symptoms(ds, va)).reshape(len(va), -1)
    y_va = np.asarray(multilabel(va, ds.herbs)).reshape(len(va), -1)
    gold = y_va.sum(1)
    nsym = np.ravel(x_va.sum(1))
    b = bucket(nsym)

    # 测试集各桶占比
    xt = np.asarray(bag_of_symptoms(ds, ds.test_ids)).reshape(len(ds.test_ids), -1)
    nst = np.ravel(xt.sum(1))
    bt = bucket(nst)
    w_test = np.array([(bt == k).mean() for k in range(4)])
    w_val = np.array([(b == k).mean() for k in range(4)])
    print('桶占比  验证:', np.round(w_val, 4), ' 测试:', np.round(w_test, 4), flush=True)

    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    s_prior = row_zscore(prior.score(x_va))
    lp, lr = nb_table(x_tr, y_tr)
    s_nb = row_zscore(lp[None, :] + x_va @ lr.T)
    s_c = row_zscore(np.load(RES / 'tmp_nnC.npy'))
    s_e = row_zscore(np.load(RES / 'tmp_nnE.npy'))

    def expected(sc, w):
        """按桶占比加权的期望 F1。"""
        f = np.array([f1_at5(top5(sc[b == k]), y_va[b == k], gold[b == k]) for k in range(4)])
        return float((f * w).sum()), f

    cur = expected(s_c + s_e + 0.1 * s_prior + 0.2 * s_nb, w_test)
    print(f'现权重 按测试分布期望={cur[0]:.4f} 分桶={np.round(cur[1], 4)}', flush=True)

    best = (-1, None)
    for wc, we, wp, wn in itertools.product([0.8, 1.0, 1.2, 1.5],
                                            [0.6, 0.8, 1.0, 1.2],
                                            [0.0, 0.05, 0.1, 0.2],
                                            [0.0, 0.1, 0.2, 0.4]):
        sc = wc * s_c + we * s_e + wp * s_prior + wn * s_nb
        e, f = expected(sc, w_test)
        if e > best[0]:
            best = (e, (wc, we, wp, wn), f)
    print(f'最优（按测试分布）权重={best[1]} 期望={best[0]:.4f} 分桶={np.round(best[2], 4)}', flush=True)

    # 同时给出"按验证分布最优"的对照，避免过拟合到单一桶
    best_v = (-1, None)
    for wc, we, wp, wn in itertools.product([0.8, 1.0, 1.2, 1.5],
                                            [0.6, 0.8, 1.0, 1.2],
                                            [0.0, 0.05, 0.1, 0.2],
                                            [0.0, 0.1, 0.2, 0.4]):
        sc = wc * s_c + we * s_e + wp * s_prior + wn * s_nb
        e = expected(sc, w_val)[0]
        if e > best_v[0]:
            best_v = (e, (wc, we, wp, wn))
    print(f'最优（按验证分布）权重={best_v[1]} 验证期望={best_v[0]:.4f}', flush=True)

    # 稳健性：分桶最优权重只对多症状桶放宽神经与统计项的相对比例
    for name, wv in [('现权重', (1.0, 1.0, 0.1, 0.2)), ('按测试分布最优', best[1]),
                     ('按验证分布最优', best_v[1])]:
        sc = wv[0] * s_c + wv[1] * s_e + wv[2] * s_prior + wv[3] * s_nb
        a = expected(sc, w_test)[0]
        v = expected(sc, w_val)[0]
        print(f'{name:14s} 验证口径={v:.4f} 测试口径={a:.4f}', flush=True)


if __name__ == '__main__':
    main()