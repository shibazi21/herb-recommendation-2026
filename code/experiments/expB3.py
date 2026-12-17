"""实验 B3：先验特征注入、药材共现平滑、多模型加权融合（切块验证集）。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from expB1 import block_split
from expB2 import nb_scores
from fusion_rec import (N_HERB, N_SYMPTOM, OneHiddenRanker, SymptomHerbPrior, bag_of_symptoms,
                        f1_at5, load_dataset, multilabel, row_zscore, top5)
from struct_fusion import set_freq

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)

    s_prior = row_zscore(SymptomHerbPrior(0.1, True).fit(x_tr, y_tr).score(x_va))
    s_nb = nb_scores(x_tr, y_tr, x_va)
    s_set = row_zscore(set_freq(tr, x_tr, y_tr, x_va))

    # C 配置：h512 e80 d0.2，2 个种子
    t0 = time.time()
    parts = []
    for sd in (7, 17):
        m = OneHiddenRanker(x_tr.shape[1], d_hidden=512, dropout=0.2, epochs=80, seed=sd)
        m.fit(x_tr, y_tr)
        parts.append(row_zscore(m.score(x_va)))
    s_nn = np.mean(parts, 0)
    print(f'C: {f1_at5(top5(s_nn), y_va, gold):.4f} ({time.time()-t0:.0f}s)', flush=True)

    # F：药材共现平滑
    co = (y_tr.T @ y_tr).astype(np.float32)
    np.fill_diagonal(co, 0)
    co /= (co.sum(1, keepdims=True) + 1e-9)
    for lam in (0.05, 0.1, 0.2):
        sm = row_zscore(s_nn + lam * (s_nn @ co))
        print(f'共现平滑 lam={lam}: {f1_at5(top5(sm), y_va, gold):.4f}', flush=True)

    # E：先验作为输入特征
    pf_tr = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr).score(x_tr)
    pf_tr = (pf_tr - pf_tr.mean(1, keepdims=True)) / (pf_tr.std(1, keepdims=True) + 1e-9)
    x_tr2 = np.concatenate([x_tr, pf_tr.astype(np.float32)], 1)
    x_va2 = np.concatenate([x_va, s_prior.astype(np.float32)], 1)
    parts = []
    for sd in (7, 17):
        m = OneHiddenRanker(x_tr2.shape[1], d_hidden=512, dropout=0.2, epochs=80, seed=sd)
        m.fit(x_tr2, y_tr)
        parts.append(row_zscore(m.score(x_va2)))
    s_nn_feat = np.mean(parts, 0)
    print(f'E(先验特征): {f1_at5(top5(s_nn_feat), y_va, gold):.4f}', flush=True)

    # G：融合权重（半折交叉验证）
    rng = np.random.default_rng(11)
    idx = rng.permutation(len(va))
    halves = [idx[:len(idx) // 2], idx[len(idx) // 2:]]
    grid = [(a, b, c) for a in (0.2, 0.4, 0.6) for b in (0.0, 0.2, 0.4) for c in (0.0, 0.1, 0.2)]
    tot = 0.0
    for tune, test in (halves, halves[::-1]):
        best = (None, -1)
        for a, b, c in grid:
            f = f1_at5(top5(s_nn[tune] + a * s_prior[tune] + b * s_nb[tune] + c * s_set[tune]),
                       y_va[tune], gold[tune])
            if f > best[1]:
                best = ((a, b, c), f)
        f_out = f1_at5(top5(s_nn[test] + best[0][0] * s_prior[test] + best[0][1] * s_nb[test]
                            + best[0][2] * s_set[test]), y_va[test], gold[test])
        tot += f_out * len(test)
        print(f'调参折 {best[0]} ({best[1]:.4f}) -> 留出 {f_out:.4f}', flush=True)
    print(f'融合半折 CV = {tot/len(va):.4f}', flush=True)

    np.save('result/tmp_nnC.npy', s_nn)
    np.save('result/tmp_nnE.npy', s_nn_feat)


if __name__ == '__main__':
    main()