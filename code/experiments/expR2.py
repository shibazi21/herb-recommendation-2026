"""实验 R1：学习排序（LightGBM）把统计信号组合成逐药打分。

候选生成：每条记录取 先验 top-40 ∪ 朴素贝叶斯 top-40 ∪ 全局热门 top-10。
特征：先验分、NB 分、药物热度、症状-药物共现次数（max/sum/min）、症状稀有度、
      PMI、两个信号的排名、症状数、该药在该症状下的排名等。
验证协议：按编号切块（0..21609 训练，21610..27011 验证）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import lightgbm as lgb

from fusion_rec import (N_HERB, N_SYMPTOM, bag_of_symptoms, f1_at5, load_dataset, multilabel,
                        top5)
from expB1 import block_split

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')
N_CAND = 40


def build_stat_tables(x_tr, y_tr):
    cnt = (x_tr.T @ y_tr).astype(np.float32)         # 390 x 805
    n_s = x_tr.sum(0).astype(np.float32)             # 390
    n_rec = x_tr.shape[0]
    p_h = ((y_tr.sum(0) + 0.5) / (n_rec + 0.5)).astype(np.float32)
    prob = (cnt + 0.1) / (n_s[:, None] + 0.1 * N_HERB)
    w = np.log(1.0 + n_rec / np.maximum(n_s, 1.0))
    prior_mat = (np.log(prob) * w[:, None]).astype(np.float32)
    p_s_h = (cnt.T + 0.3) / (y_tr.sum(0)[:, None] + 0.3 * N_SYMPTOM)
    p_s = (n_s + 0.3) / (n_rec + 0.3 * N_SYMPTOM)
    nb_mat = (np.log(p_s_h) - np.log(p_s)[None, :]).astype(np.float32)   # 805 x 390
    return cnt, n_s, p_h, prior_mat, nb_mat


def candidates(x_q, s_prior, s_nb, p_h, n_cand=N_CAND):
    pop_rank = np.argsort(-p_h)[:10]
    out = []
    for i in range(len(x_q)):
        out.append(np.unique(np.concatenate([
            np.argsort(-s_prior[i])[:n_cand], np.argsort(-s_nb[i])[:n_cand], pop_rank])))
    return out


def features_for(x_q, y_q, tabs, cands):
    cnt, n_s, p_h, prior_mat, nb_mat = tabs
    s_prior = x_q @ prior_mat
    s_nb = x_q @ nb_mat.T + np.log(p_h)[None, :]
    rows, sizes, labels = [], [], []
    for i, cand in enumerate(cands):
        syms = np.flatnonzero(x_q[i])
        c_cnt = cnt[syms][:, cand]                              # |S| x |cand|
        pmi = np.log((c_cnt + 0.1) / (n_s[syms][:, None] + 0.1)
                     / np.maximum(p_h[cand][None, :], 1e-6))
        rank_prior = np.argsort(np.argsort(-s_prior[i][cand]))
        rank_nb = np.argsort(np.argsort(-s_nb[i][cand]))
        rank_cnt = np.argsort(np.argsort(-c_cnt, axis=0), axis=0)
        f = np.column_stack([
            s_prior[i][cand], s_nb[i][cand], np.log(p_h[cand] + 1e-9),
            c_cnt.max(0), c_cnt.sum(0), c_cnt.min(0),
            np.full(len(cand), n_s[syms].max(), np.float32),
            np.full(len(cand), n_s[syms].min(), np.float32),
            pmi.max(0), pmi.mean(0),
            rank_prior, rank_nb, (rank_cnt < 5).sum(0),
            np.full(len(cand), len(syms), np.float32),
        ]).astype(np.float32)
        rows.append(f)
        sizes.append(len(cand))
        labels.append(y_q[i][cand])
    return np.vstack(rows), np.concatenate(labels).astype(np.float32), sizes


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)

    tabs = build_stat_tables(x_tr, y_tr)
    cnt, n_s, p_h, prior_mat, nb_mat = tabs
    s_prior = x_va @ prior_mat
    s_nb = x_va @ nb_mat.T + np.log(p_h)[None, :]
    print(f'prior {f1_at5(top5(s_prior), y_va, gold):.4f}  '
          f'nb {f1_at5(top5(s_nb), y_va, gold):.4f}', flush=True)

    cands_tr = candidates(x_tr, x_tr @ prior_mat, x_tr @ nb_mat.T + np.log(p_h)[None, :], p_h)
    cands_va = candidates(x_va, s_prior, s_nb, p_h)
    X_tr, yt_tr, g_tr = features_for(x_tr, y_tr, tabs, cands_tr)
    X_va, yt_va, g_va = features_for(x_va, y_va, tabs, cands_va)
    print('train 矩阵', X_tr.shape, '正例率', round(float(yt_tr.mean()), 4), flush=True)

    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[5], label_gain=[0,1,2,3,4,5,6,7,8,9,10], learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8,
                  bagging_freq=1, verbose=-1, num_threads=4)
    train_set = lgb.Dataset(X_tr, yt_tr, group=g_tr)
    valid_set = lgb.Dataset(X_va, yt_va, group=g_va, reference=train_set)
    model = lgb.train(params, train_set, num_boost_round=800, valid_sets=[valid_set],
                      callbacks=[lgb.early_stopping(80), lgb.log_evaluation(200)])
    pred = model.predict(X_va, num_iteration=model.best_iteration)

    sc = np.full((len(x_va), N_HERB), -1e9, np.float32)
    i = 0
    for j, (g, cand) in enumerate(zip(g_va, cands_va)):
        sc[j, cand] = pred[i:i + g]
        i += g
    f1 = f1_at5(top5(sc), y_va, gold)
    print(f'LGB 重排 F1@5 = {f1:.4f}（best_iter={model.best_iteration}）', flush=True)

    gain = model.feature_importance('gain')
    names = ['prior', 'nb', 'logpop', 'cnt_max', 'cnt_sum', 'cnt_min', 'ns_max', 'ns_min',
             'pmi_max', 'pmi_mean', 'rank_prior', 'rank_nb', 'top5_cnt', 'nsym']
    order = np.argsort(-gain)
    print('特征增益:', [(names[k], round(float(gain[k]))) for k in order[:8]])

    # 与先验分数线性混合
    for a in (0.3, 0.5, 0.7):
        mix = a * sc + (1 - a) * (s_prior - s_prior.max(1, keepdims=True))
        print(f'LGB*{a} + prior*{1-a} -> {f1_at5(top5(mix), y_va, gold):.4f}', flush=True)


if __name__ == '__main__':
    main()
