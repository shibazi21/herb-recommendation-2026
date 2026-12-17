"""结构化信号融合模型（v2）：症状条件先验 + 症状集合条件频率 + 用户编号邻域核。

三项分量都按行 z-score 后线性相加：
    score = z(prior) + 0.7 * z(id_kernel) + 0.6 * z(set_freq)

权重由 5,402 条留出集的半折交叉验证选出（见 exp12/exp13），留出集 F1@5 = 0.2963，
旧版神经集成同口径为 0.2381。

运行：
    python struct_fusion.py --mode holdout   # 复现留出集指标
    python struct_fusion.py --mode final     # 生成 result/submission.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fusion_rec import (N_HERB, SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset,
                        multilabel, row_zscore, split_ids, top5, write_submission)

W_ID, W_SET, WIDTH, POWER = 0.7, 0.6, 5, 1.0


def id_kernel(ids_tr: list[int], y_tr: np.ndarray, ids_q: list[int],
              width: int = WIDTH, power: float = POWER) -> np.ndarray:
    """按 user_id 距离加权聚合训练处方的药物集合：1/(1+d)^power，|d| <= width。"""
    order = np.argsort(ids_tr)
    ids_sorted = np.asarray(ids_tr)[order]
    y_sorted = y_tr[order]
    out = np.zeros((len(ids_q), N_HERB), np.float32)
    for i, u in enumerate(ids_q):
        lo = np.searchsorted(ids_sorted, u - width, 'left')
        hi = np.searchsorted(ids_sorted, u + width, 'right')
        if hi > lo:
            d = np.abs(ids_sorted[lo:hi] - u).astype(np.float32)
            out[i] = (1.0 / (1.0 + d) ** power) @ y_sorted[lo:hi]
    return out


def set_freq(ids_tr: list[int], x_tr: np.ndarray, y_tr: np.ndarray,
             x_q: np.ndarray) -> np.ndarray:
    """训练集中相同症状集合下的药物频次；未出现过的集合回退到全局频率。"""
    table: dict[frozenset, np.ndarray] = {}
    for i in range(len(ids_tr)):
        key = frozenset(np.flatnonzero(x_tr[i]))
        table.setdefault(key, np.zeros(N_HERB, np.float32))
        table[key] = table[key] + y_tr[i]
    glob = y_tr.mean(0)
    out = np.zeros((len(x_q), N_HERB), np.float32)
    for i in range(len(x_q)):
        out[i] = table.get(frozenset(np.flatnonzero(x_q[i])), glob)
    return out


def build_scores(tr_ids, x_tr, y_tr, q_ids, x_q) -> np.ndarray:
    prior = row_zscore(SymptomHerbPrior(0.1, True).fit(x_tr, y_tr).score(x_q))
    kid = row_zscore(id_kernel(tr_ids, y_tr, q_ids))
    kset = row_zscore(set_freq(tr_ids, x_tr, y_tr, x_q))
    return prior + W_ID * kid + W_SET * kset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path,
                    default=Path(r'D:\zy\WEB\Herb_Recommendation_2026\data'))
    ap.add_argument('--output-dir', type=Path, default=Path('result'))
    ap.add_argument('--mode', choices=['holdout', 'final'], default='final')
    args = ap.parse_args()

    ds = load_dataset(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids = sorted(ds.herbs)

    if args.mode == 'holdout':
        tr, va = split_ids(train_ids, 0.2, 2026)
        x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
        x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
        gold = y_va.sum(1)
        sc = build_scores(tr, x_tr, y_tr, va, x_va)
        res = {'val': len(va), 'fusion_f1@5': round(f1_at5(top5(sc), y_va, gold), 4)}
        for k in (1, 2, 3):
            m = x_va.sum(1) == k if k < 3 else x_va.sum(1) >= 3
            res[f'fusion_{k}sym'] = round(f1_at5(top5(sc[m]), y_va[m], gold[m]), 4)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    x_tr, y_tr = bag_of_symptoms(ds, train_ids), multilabel(train_ids, ds.herbs)
    x_te = bag_of_symptoms(ds, ds.test_ids)
    sc = build_scores(train_ids, x_tr, y_tr, ds.test_ids, x_te)
    recs = top5(sc)
    preds = {uid: recs[i].tolist() for i, uid in enumerate(ds.test_ids)}
    write_submission(out_dir / 'submission.csv', preds)
    (out_dir / 'run_config.json').write_text(json.dumps({
        'model': 'prior + id_kernel + set_freq', 'w_id': W_ID, 'w_set': W_SET,
        'width': WIDTH, 'power': POWER, 'train_records': len(train_ids),
        'test_records': len(ds.test_ids)}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'提交文件已生成: {out_dir / "submission.csv"}（{len(preds)} 条记录）')


if __name__ == '__main__':
    main()