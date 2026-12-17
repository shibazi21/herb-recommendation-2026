# -*- coding: utf-8 -*-
"""外部知识实验 Ext-2：不把外部知识当打分项，而是当**输入特征**喂给网络，
由模型自己学「外部知识与经验统计如何互补」的门控。

对比：分支 C（仅症状多热）vs 分支 F（症状多热 + 805 维外部匹配特征），同规模同种子。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from expExt1 import block_split, ext_score, load_ext
from fusion_rec import (N_HERB, N_SYMPTOM, OneHiddenRanker, SymptomHerbPrior, bag_of_symptoms,
                        f1_at5, load_dataset, multilabel, row_zscore, top5)

DATA = Path(r'C:\zy\WEB\Herb_Recommendation_2026\data')
RES = Path(r'C:\zy\WEB\herb_fusion\result')
SEEDS = (7, 17, 27)


def ext_feature(M, x):
    """每条记录 -> 805 维外部特征：对其症状的 bm25 打分成并集后取 log1p 并行归一化。"""
    S = ext_score(M, 'bm25')
    fe = x @ S
    fe = np.log1p(fe)
    n = np.linalg.norm(fe, axis=1, keepdims=True)
    return fe / np.maximum(n, 1e-8)


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)

    M = load_ext()
    fe_tr, fe_va = ext_feature(M, x_tr), ext_feature(M, x_va)
    has = (fe_va.sum(1) > 0).mean()
    print(f'有外部特征的验证记录占比 {has:.1%}', flush=True)

    res = {}
    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    z_prior = row_zscore(prior.score(x_va))
    cnt = x_tr.T @ y_tr
    n_h = y_tr.sum(0)
    p_h = (n_h + 0.5) / (len(tr) + 0.5)
    p_s_h = (cnt.T + 0.3) / (n_h[:, None] + 0.3 * N_SYMPTOM)
    loglik = np.log(p_s_h) - np.log((x_tr.sum(0) + 0.3) / (len(tr) + 0.3 * N_SYMPTOM))[None, :]
    z_nb = row_zscore(np.log(p_h)[None, :] + x_va @ loglik.T)
    zC = row_zscore(np.load(RES / 'tmp_nnC.npy').astype(np.float64))
    zE = row_zscore(np.load(RES / 'tmp_nnE.npy').astype(np.float64))
    base = zC + zE + 0.1 * z_prior + 0.2 * z_nb
    res['v3_base'] = f1_at5(top5(base), y_va, gold)

    # 分支 F：症状多热 + 外部特征
    xF_tr = np.hstack([x_tr, fe_tr]).astype(np.float64)
    xF_va = np.hstack([x_va, fe_va]).astype(np.float64)
    sc = []
    for sd in SEEDS:
        m = OneHiddenRanker(xF_tr.shape[1], d_hidden=512, dropout=0.2, lr=3e-3, epochs=80, seed=sd)
        m.fit(xF_tr, y_tr)
        sc.append(row_zscore(m.score(xF_va)))
        print('seed', sd, 'done', flush=True)
    zF = np.mean(sc, 0)
    np.save(RES / 'tmp_nnF.npy', zF)
    res['branchF_alone'] = f1_at5(top5(zF), y_va, gold)

    for w in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        res[f'v3+{w}F'] = f1_at5(top5(base + w * zF), y_va, gold)
    # 用 F 替换 C、或与 C+E 并列
    for w in (0.2, 0.3, 0.5):
        res[f'C+E+F*{w}'] = f1_at5(top5(zC + zE + w * zF + 0.1 * z_prior + 0.2 * z_nb), y_va, gold)

    n_sym = x_va.sum(1)
    for tag, sel in (('1症状', n_sym == 1), ('2症状', n_sym == 2), ('>=3症状', n_sym >= 3)):
        res[f'bucket_{tag}_F'] = f1_at5(top5(zF[sel]), y_va[sel], gold[sel])
        res[f'bucket_{tag}_base'] = f1_at5(top5(base[sel]), y_va[sel], gold[sel])

    out = {k: round(float(v), 5) for k, v in res.items()}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    (RES / 'ext2.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
