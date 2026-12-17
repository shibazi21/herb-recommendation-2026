"""实验 K1：症状核经验贝叶斯平滑。

思路：单症状记录占 69%，每个症状平均只有约 45 条共现样本，直接查表 P(h|s) 方差极大。
若症状 s 与 s' 在处方中共现（临床相关），则两者关于药材的条件分布应当相近，
可以用共现核把邻近症状的统计量借过来，等价于对 P(h|s) 做经验贝叶斯收缩：

    P̃(h|s) = [c_sh + λ · Σ_{s'} K(s,s')·n_{s'}·P(h|s')] / [n_s + λ · Σ_{s'} K(s,s')·n_{s'}]

K 由症状共现矩阵做 PPMI + 行归一化得到，λ 控制借力的强度。
与之前试过的"药名语义平滑"不同：这里的邻接来自数据中的真实共现，而非字面相似。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from fusion_rec import (SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset, multilabel,
                        row_zscore, top5)
from fusion_v3 import nb_table

DATA = Path(r'C:\zy\WEB\Herb_Recommendation_2026\data')


def symptom_kernel(x_tr, power=1.0, topk=0):
    """症状共现 → PPMI → 行归一化（对角置 0）。"""
    C = x_tr.T @ x_tr
    np.fill_diagonal(C, 0.0)
    tot = C.sum()
    pw = C.sum(1, keepdims=True)
    pw = np.maximum(pw, 1.0)
    pmi = np.log(np.maximum(C * tot / (pw @ pw.T), 1e-12))
    K = np.maximum(pmi, 0.0) ** power
    # 只保留每个症状最强的 topk 个邻居（0 表示全保留）
    if topk:
        for i in range(K.shape[0]):
            row = K[i]
            if (row > 0).sum() > topk:
                thr = np.partition(row, -topk)[-topk]
                row[row < thr] = 0.0
    np.fill_diagonal(K, 0.0)
    d = K.sum(1, keepdims=True)
    return K / np.maximum(d, 1e-12)


def smoothed_prior(x_tr, y_tr, x_q, K, lam, idf=True):
    cnt = (x_tr.T @ y_tr).astype(np.float64)             # 390 x 805
    n_s = x_tr.sum(0).astype(np.float64)                 # 390
    n_rec = x_tr.shape[0]
    p_h = y_tr.sum(0) / n_rec                            # 全局频率，用于兜底
    prob = (cnt + 0.1) / (n_s[:, None] + 0.1 * 805)      # 基础平滑频率
    # 邻居加权池化：对每个症状，把邻居的症状-药材计数按核权重与样本量加权平均
    pool_w = K * n_s[None, :]                            # 390 x 390
    wsum = pool_w.sum(1, keepdims=True)
    pool = (pool_w @ cnt) / np.maximum(wsum, 1e-9)
    pool = np.where(wsum > 1e-9, pool, p_h[None, :])
    mass = lam * wsum                                    # 借来的等效样本量
    post = (cnt + mass * pool) / np.maximum(n_s[:, None] + mass, 1e-9)
    post = np.where(n_s[:, None] > 0, post, p_h[None, :])
    post = np.clip(post, 1e-7, None)
    w = np.log(1.0 + n_rec / np.maximum(n_s, 1.0)) if idf else np.ones(390)
    return x_q @ (np.log(post) * w[:, None])


def main():
    ds = load_dataset(DATA)
    ids = sorted(ds.herbs)
    n_val = int(round(len(ids) * 0.2))
    tr, va = ids[:-n_val], ids[-n_val:]
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    x_tr = np.asarray(x_tr).reshape(len(tr), -1)
    x_va = np.asarray(x_va).reshape(len(va), -1)
    y_tr = np.asarray(y_tr).reshape(len(tr), -1)
    y_va = np.asarray(y_va).reshape(len(va), -1)
    gold = y_va.sum(1)
    nsym = np.ravel(x_va.sum(1))
    m1 = nsym == 1

    def show(tag, sc):
        print(f'{tag:30s} 全部 {f1_at5(top5(sc), y_va, gold):.4f}  '
              f'单症状 {f1_at5(top5(sc[m1]), y_va[m1], gold[m1]):.4f}', flush=True)

    base = row_zscore(SymptomHerbPrior(0.1, True).fit(x_tr, y_tr).score(x_va))
    show('原查表先验', base)

    for power in (0.5, 1.0):
        for topk in (0, 10, 30):
            K = symptom_kernel(x_tr, power, topk)
            nz = (K > 0).sum(1)
            print(f'  核 power={power} topk={topk} 平均邻居数 {nz.mean():.1f}', flush=True)
            for lam in (0.3, 1.0, 3.0, 10.0):
                sc = row_zscore(smoothed_prior(x_tr, y_tr, x_va, K, lam))
                show(f'  平滑 λ={lam}', sc)


if __name__ == '__main__':
    main()