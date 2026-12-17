"""v3 模型：双分支神经集成 + 先验/朴素贝叶斯后融合。

分支 C：症状多热 → 单隐层 512（dropout 0.2）→ 805 维打分，BCE，80 轮，3 个种子。
分支 E：同上，但输入额外拼接“症状-药物条件概率对数”的归一化特征（3 个种子）。
打分：z(C) + z(E) + 0.1·z(prior) + 0.2·z(NB)，行内 z-score 后相加，取 Top-5。

本地验证协议与真实划分一致：训练 user_id 0..21609、验证 21610..27011（按编号切块，
不能用随机划分，否则相邻编号会泄漏）。留出集 F1@5 = 0.2339。

运行：
    python fusion_v3.py --mode holdout
    python fusion_v3.py --mode final
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fusion_rec import (N_HERB, N_SYMPTOM, OneHiddenRanker, SymptomHerbPrior, bag_of_symptoms,
                        f1_at5, load_dataset, multilabel, row_zscore, top5, write_submission)

SEEDS = (7, 17, 27)
HIDDEN, DROPOUT, EPOCHS = 512, 0.2, 80
W_PRIOR, W_NB = 0.1, 0.2


def nb_table(x: np.ndarray, y: np.ndarray):
    """朴素贝叶斯参数：log P(h) 与 log P(s|h)/P(s)。"""
    cnt = x.T @ y
    n_h = y.sum(0)
    n_rec = len(x)
    p_h = (n_h + 0.5) / (n_rec + 0.5)
    p_s_h = (cnt.T + 0.3) / (n_h[:, None] + 0.3 * N_SYMPTOM)
    p_s = (x.sum(0) + 0.3) / (n_rec + 0.3 * N_SYMPTOM)
    return np.log(p_h), np.log(p_s_h) - np.log(p_s)[None, :]


def prior_feature(prior: SymptomHerbPrior, x: np.ndarray) -> np.ndarray:
    f = prior.score(x)
    return ((f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-9)).astype(np.float32)


def fit_branch(x_tr, y_tr, x_q, seeds, use_prior_feat=None):
    """训练一个分支的多种子集成，返回行内 z-score 平均后的打分。"""
    out = []
    for sd in seeds:
        m = OneHiddenRanker(x_tr.shape[1], d_hidden=HIDDEN, dropout=DROPOUT,
                            lr=3e-3, epochs=EPOCHS, seed=sd)
        m.fit(x_tr, y_tr)
        out.append(row_zscore(m.score(x_q)))
        print(f'    seed={sd} 完成', flush=True)
    return np.mean(out, 0)


def predict(tr_ids, x_tr, y_tr, q_ids, x_q, tag=''):
    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    log_ph, log_ratio = nb_table(x_tr, y_tr)

    s_prior = row_zscore(prior.score(x_q))
    s_nb = row_zscore(log_ph[None, :] + x_q @ log_ratio.T)

    print(f'  分支 C（多热输入）{tag}', flush=True)
    s_c = fit_branch(x_tr, y_tr, x_q, SEEDS)

    print(f'  分支 E（多热 + 先验特征）{tag}', flush=True)
    pf_tr, pf_q = prior_feature(prior, x_tr), prior_feature(prior, x_q)
    s_e = fit_branch(np.concatenate([x_tr, pf_tr], 1), y_tr,
                     np.concatenate([x_q, pf_q], 1), SEEDS)

    return s_c + s_e + W_PRIOR * s_prior + W_NB * s_nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path,
                    default=Path(r'D:\zy\WEB\Herb_Recommendation_2026\data'))
    ap.add_argument('--output-dir', type=Path, default=Path('result'))
    ap.add_argument('--mode', choices=['holdout', 'final'], default='final')
    args = ap.parse_args()

    ds = load_dataset(args.data_dir)
    train_ids = sorted(ds.herbs)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.mode == 'holdout':
        n_val = int(round(len(train_ids) * 0.2))
        tr, va = train_ids[:-n_val], train_ids[-n_val:]
        x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
        x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
        gold = y_va.sum(1)
        sc = predict(tr, x_tr, y_tr, va, x_va, tag='(holdout)')
        res = {'val': len(va), 'f1@5': round(f1_at5(top5(sc), y_va, gold), 4)}
        nsym = x_va.sum(1)
        for k in (1, 2, 3):
            m = nsym == k if k < 3 else nsym >= 3
            res[f'{k}症状'] = round(f1_at5(top5(sc[m]), y_va[m], gold[m]), 4)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    x_tr, y_tr = bag_of_symptoms(ds, train_ids), multilabel(train_ids, ds.herbs)
    x_te = bag_of_symptoms(ds, ds.test_ids)
    sc = predict(train_ids, x_tr, y_tr, ds.test_ids, x_te)
    recs = top5(sc)
    preds = {uid: recs[i].tolist() for i, uid in enumerate(ds.test_ids)}
    write_submission(out_dir / 'submission.csv', preds)
    (out_dir / 'run_config.json').write_text(json.dumps({
        'model': 'z(C)+z(E)+0.1*prior+0.2*NB', 'hidden': HIDDEN, 'dropout': DROPOUT,
        'epochs': EPOCHS, 'seeds': list(SEEDS), 'w_prior': W_PRIOR, 'w_nb': W_NB,
        'train_records': len(train_ids), 'test_records': len(ds.test_ids)}, indent=2,
        ensure_ascii=False), encoding='utf-8')
    print(f'提交文件已生成: {out_dir / "submission.csv"}（{len(preds)} 条记录，'
          f'{time.time()-t0:.0f}s）')


if __name__ == '__main__':
    main()