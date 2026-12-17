"""实验 R3：把神经打分作为特征接入 Lambdarank 重排（5 折按编号切块生成 OOF 打分）。

流程：
    1. 训练块内按连续编号切 5 折，轮流留一折训练神经分支，得到训练块的 OOF 打分；
    2. 候选 = 先验 top40 ∪ NB top40 ∪ 神经 top40 ∪ 热门 top10；
    3. 特征 = 三路打分与排名 + 共现/PMI/稀有度等统计量；
    4. 目标 = lambdarank（NDCG@5），在验证块上评估 F1@5。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb

from expB1 import block_split
from expR1 import build_stat_tables, candidates
from fusion_rec import (N_HERB, N_SYMPTOM, OneHiddenRanker, bag_of_symptoms, f1_at5,
                        load_dataset, multilabel, row_zscore, top5)

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')
N_CAND = 40
N_FOLD = 5


def oof_nn(ids, x, y, seeds=(7,), epochs=60):
    """按连续编号切 5 折，返回每条的 OOF 神经打分。"""
    n = len(ids)
    bounds = [(i * n // N_FOLD, (i + 1) * n // N_FOLD) for i in range(N_FOLD)]
    out = np.zeros((n, N_HERB), np.float32)
    for k, (lo, hi) in enumerate(bounds):
        t0 = time.time()
        mask = np.ones(n, bool)
        mask[lo:hi] = False
        parts = []
        for sd in seeds:
            m = OneHiddenRanker(x.shape[1], d_hidden=512, dropout=0.2, lr=3e-3,
                                epochs=epochs, seed=sd)
            m.fit(x[mask], y[mask])
            parts.append(row_zscore(m.score(x[lo:hi])))
        out[lo:hi] = np.mean(parts, 0)
        print(f'  折 {k+1}/{N_FOLD} 完成（{hi-lo} 条，{time.time()-t0:.0f}s）', flush=True)
    return out


def featurize(x_q, y_q, cands, tabs, s_nn):
    cnt, n_s, p_h, prior_mat, nb_mat = tabs
    s_prior = x_q @ prior_mat
    s_nb = x_q @ nb_mat.T + np.log(p_h)[None, :]
    rows, sizes, labels = [], [], []
    for i, cand in enumerate(cands):
        syms = np.flatnonzero(x_q[i])
        c_cnt = cnt[syms][:, cand]
        pmi = np.log((c_cnt + 0.1) / (n_s[syms][:, None] + 0.1) / np.maximum(p_h[cand][None, :], 1e-6))
        f = np.column_stack([
            s_prior[i][cand], s_nb[i][cand], s_nn[i][cand], np.log(p_h[cand] + 1e-9),
            c_cnt.max(0), c_cnt.sum(0), c_cnt.min(0),
            np.full(len(cand), n_s[syms].max(), np.float32),
            np.full(len(cand), n_s[syms].min(), np.float32),
            pmi.max(0), pmi.mean(0),
            np.argsort(np.argsort(-s_prior[i][cand])),
            np.argsort(np.argsort(-s_nb[i][cand])),
            np.argsort(np.argsort(-s_nn[i][cand])),
            (np.argsort(np.argsort(-c_cnt, axis=0), axis=0) < 5).sum(0),
            np.full(len(cand), len(syms), np.float32),
        ]).astype(np.float32)
        rows.append(f)
        sizes.append(len(cand))
        labels.append(y_q[i][cand])
    return np.vstack(rows), np.concatenate(labels).astype(np.float32), sizes


def cand_set(x_q, s_prior, s_nb, s_nn, p_h):
    pop = np.argsort(-p_h)[:10]
    out = []
    for i in range(len(x_q)):
        out.append(np.unique(np.concatenate([
            np.argsort(-s_prior[i])[:N_CAND], np.argsort(-s_nb[i])[:N_CAND],
            np.argsort(-s_nn[i])[:N_CAND], pop])))
    return out


def restore(pred, sizes, cands, n_rows):
    sc = np.full((n_rows, N_HERB), -1e9, np.float32)
    i = 0
    for j, (g, cand) in enumerate(zip(sizes, cands)):
        sc[j, cand] = pred[i:i + g]
        i += g
    return sc


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)
    tabs = build_stat_tables(x_tr, y_tr)
    cnt, n_s, p_h, prior_mat, nb_mat = tabs

    print('生成训练块 OOF 神经打分…', flush=True)
    nn_tr = oof_nn(tr, x_tr, y_tr)
    np.save('result/oof_nn_train.npy', nn_tr)

    print('训练全量神经分支并给验证块打分…', flush=True)
    m = OneHiddenRanker(x_tr.shape[1], d_hidden=512, dropout=0.2, lr=3e-3, epochs=60, seed=7)
    m.fit(x_tr, y_tr)
    nn_va = row_zscore(m.score(x_va))

    s_prior_tr, s_nb_tr = x_tr @ prior_mat, x_tr @ nb_mat.T + np.log(p_h)[None, :]
    s_prior_va, s_nb_va = x_va @ prior_mat, x_va @ nb_mat.T + np.log(p_h)[None, :]
    c_tr = cand_set(x_tr, s_prior_tr, s_nb_tr, nn_tr, p_h)
    c_va = cand_set(x_va, s_prior_va, s_nb_va, nn_va, p_h)

    X_tr, yt_tr, g_tr = featurize(x_tr, y_tr, c_tr, tabs, nn_tr)
    X_va, yt_va, g_va = featurize(x_va, y_va, c_va, tabs, nn_va)
    print('矩阵', X_tr.shape, flush=True)

    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[5],
                  label_gain=list(range(11)), learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8,
                  bagging_freq=1, verbose=-1, num_threads=4)
    model = lgb.train(params, lgb.Dataset(X_tr, yt_tr, group=g_tr), num_boost_round=1000,
                      valid_sets=[lgb.Dataset(X_va, yt_va, group=g_va)],
                      callbacks=[lgb.early_stopping(80), lgb.log_evaluation(200)])
    pred = model.predict(X_va, num_iteration=model.best_iteration)
    sc = restore(pred, g_va, c_va, len(x_va))
    print(f'R3 F1@5 = {f1_at5(top5(sc), y_va, gold):.4f} '
          f'(iter={model.best_iteration})', flush=True)
    names = ['prior', 'nb', 'nn', 'logpop', 'cnt_max', 'cnt_sum', 'cnt_min', 'ns_max',
             'ns_min', 'pmi_max', 'pmi_mean', 'rank_prior', 'rank_nb', 'rank_nn', 'top5_cnt', 'nsym']
    gain = model.feature_importance('gain')
    order = np.argsort(-gain)
    print('特征增益:', [(names[k], round(float(gain[k]))) for k in order[:8]])
    np.save('result/tmp_r3_val_scores.npy', sc)


if __name__ == '__main__':
    main()