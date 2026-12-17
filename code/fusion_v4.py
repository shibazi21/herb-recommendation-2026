"""v4：在 v3 的基础上扩大集成（5 种子 + 一路小容量网络），先验证再提交。

分支 C：多热输入，h512 d0.2 e80，5 个种子
分支 E：多热 + 先验特征，h512 d0.2 e80，5 个种子
分支 F：多热输入，h256 d0.3 e60，2 个种子（小容量，增加多样性）
融合：z(C) + z(E) + 0.5·z(F) + 0.1·z(prior) + 0.2·z(NB)

运行：
    python fusion_v4.py --mode holdout   # 切块验证
    python fusion_v4.py --mode final
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fusion_rec import (OneHiddenRanker, SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset,
                        multilabel, row_zscore, top5, write_submission)
from fusion_v3 import nb_table, prior_feature


def ens(x_tr, y_tr, x_q, seeds, hidden, dropout, epochs):
    out = []
    for sd in seeds:
        m = OneHiddenRanker(x_tr.shape[1], d_hidden=hidden, dropout=dropout, lr=3e-3,
                            epochs=epochs, seed=sd)
        m.fit(x_tr, y_tr)
        out.append(row_zscore(m.score(x_q)))
    return np.mean(out, 0)


def predict(tr_ids, x_tr, y_tr, q_ids, x_q):
    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    log_ph, log_ratio = nb_table(x_tr, y_tr)
    s_prior = row_zscore(prior.score(x_q))
    s_nb = row_zscore(log_ph[None, :] + x_q @ log_ratio.T)

    t0 = time.time()
    s_c = ens(x_tr, y_tr, x_q, (7, 17, 27, 37, 47), 512, 0.2, 80)
    print(f'    分支 C 完成 {time.time()-t0:.0f}s', flush=True)
    t0 = time.time()
    pf_tr, pf_q = prior_feature(prior, x_tr), prior_feature(prior, x_q)
    s_e = ens(np.concatenate([x_tr, pf_tr], 1), y_tr, np.concatenate([x_q, pf_q], 1),
              (7, 17, 27, 37, 47), 512, 0.2, 80)
    print(f'    分支 E 完成 {time.time()-t0:.0f}s', flush=True)
    t0 = time.time()
    s_f = ens(x_tr, y_tr, x_q, (7, 17), 256, 0.3, 60)
    print(f'    分支 F 完成 {time.time()-t0:.0f}s', flush=True)

    return s_c + s_e + 0.5 * s_f + 0.1 * s_prior + 0.2 * s_nb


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
    t_all = time.time()

    if args.mode == 'holdout':
        n_val = int(round(len(train_ids) * 0.2))
        tr, va = train_ids[:-n_val], train_ids[-n_val:]
        x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
        x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
        gold = y_va.sum(1)
        sc = predict(tr, x_tr, y_tr, va, x_va)
        res = {'val': len(va), 'f1@5': round(f1_at5(top5(sc), y_va, gold), 4)}
        nsym = x_va.sum(1)
        for k in (1, 2, 3):
            m = nsym == k if k < 3 else nsym >= 3
            res[f'{k}症状'] = round(f1_at5(top5(sc[m]), y_va[m], gold[m]), 4)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        print(f'总耗时 {time.time()-t_all:.0f}s')
        return

    x_tr, y_tr = bag_of_symptoms(ds, train_ids), multilabel(train_ids, ds.herbs)
    x_te = bag_of_symptoms(ds, ds.test_ids)
    sc = predict(train_ids, x_tr, y_tr, ds.test_ids, x_te)
    recs = top5(sc)
    preds = {uid: recs[i].tolist() for i, uid in enumerate(ds.test_ids)}
    write_submission(out_dir / 'submission.csv', preds)
    (out_dir / 'run_config.json').write_text(json.dumps({
        'model': 'z(C)+z(E)+0.5z(F)+0.1prior+0.2NB', 'seeds': [7, 17, 27, 37, 47],
        'train_records': len(train_ids), 'test_records': len(ds.test_ids)}, indent=2,
        ensure_ascii=False), encoding='utf-8')
    print(f'提交文件已生成（{len(preds)} 条，{time.time()-t_all:.0f}s）')


if __name__ == '__main__':
    main()