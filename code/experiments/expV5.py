"""v5 探索：在已保存的 v3 分支打分上做融合权重搜索 + 药材名相似度平滑。

只用切块留出集（train 0..21609 / val 21610..27011），不训练任何网络，秒级完成。
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import csv

import numpy as np

from fusion_rec import (SymptomHerbPrior, bag_of_symptoms, f1_at5, load_dataset, multilabel,
                        row_zscore, top5)
from fusion_v3 import nb_table

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')
RES = Path('result')


def block_split(ids):
    n_val = int(round(len(ids) * 0.2))
    return ids[:-n_val], ids[-n_val:]


def char_matrix(names, min_n=1):
    """字符级 TF-IDF（中文名字按字切分）。"""
    vocab = {}
    for s in names:
        for ch in set(s):
            vocab.setdefault(ch, len(vocab))
    x = np.zeros((len(names), len(vocab)), np.float32)
    for i, s in enumerate(names):
        for ch in s:
            x[i, vocab[ch]] += 1.0
    df = (x > 0).sum(0)
    idf = np.log((1 + len(names)) / (1 + df)) + 1.0
    x = x * idf
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    return x


def eval_blend(sc, y, gold, nsym):
    out = {'all': round(f1_at5(top5(sc), y, gold), 4)}
    for k in (1, 2, 3):
        m = nsym == k if k < 3 else nsym >= 3
        out[f's{k if k < 3 else "3+"}'] = round(f1_at5(top5(sc[m]), y[m], gold[m]), 4)
    return out


def main():
    ds = load_dataset(DATA)
    ids = sorted(ds.herbs)
    tr, va = block_split(ids)
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)
    nsym = x_va.sum(1)

    prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
    s_prior = row_zscore(prior.score(x_va))
    log_ph, log_ratio = nb_table(x_tr, y_tr)
    s_nb = row_zscore(log_ph[None, :] + x_va @ log_ratio.T)
    s_c = row_zscore(np.load(RES / 'tmp_nnC.npy'))
    s_e = row_zscore(np.load(RES / 'tmp_nnE.npy'))

    base = 1.0 * s_c + 1.0 * s_e + 0.1 * s_prior + 0.2 * s_nb
    print('v3 原配置:', json.dumps(eval_blend(base, y_va, gold, nsym), ensure_ascii=False),
          flush=True)

    # 1) 全局融合权重网格
    best = (0, None, None)
    for wc, we, wp, wn in itertools.product([0.6, 0.8, 1.0, 1.2, 1.4],
                                            [0.6, 0.8, 1.0, 1.2, 1.4],
                                            [0.0, 0.05, 0.1, 0.15, 0.25],
                                            [0.0, 0.1, 0.2, 0.3, 0.45]):
        sc = wc * s_c + we * s_e + wp * s_prior + wn * s_nb
        f = f1_at5(top5(sc), y_va, gold)
        if f > best[0]:
            best = (f, (wc, we, wp, wn), sc)
    print(f'全局最优权重 {best[1]} -> {best[0]:.4f}', flush=True)
    print('   分桶:', json.dumps(eval_blend(best[2], y_va, gold, nsym), ensure_ascii=False))

    # 2) 药材名字符相似度平滑
    herbs = sorted(csv.DictReader((DATA / 'items.csv').open(encoding='utf-8-sig')),
                   key=lambda r: int(r['item_id']))
    H = char_matrix([r['herb_name'] for r in herbs])
    S = H @ H.T
    np.fill_diagonal(S, 0.0)
    print(f'字符相似度：非零邻居均值 {S[S > 0].mean():.3f}，'
          f'每味药相似度>0.5 的邻居数 {(S > 0.5).sum(1).mean():.1f}', flush=True)
    for lam in (0.05, 0.1, 0.2):
        sc = best[2] + lam * ((best[2] @ S.T) / np.maximum(S.sum(1, keepdims=True), 1e-6).T)
        print(f'  字符平滑 λ={lam}: {f1_at5(top5(sc), y_va, gold):.4f}', flush=True)

    # 3) 直接对每个药材行列做归一化后的相似度传播（不含自环）
    Ssum = np.maximum(S.sum(1, keepdims=True), 1e-6)
    for lam in (0.05, 0.1, 0.2, 0.3):
        sc = (1 - lam) * best[2] + lam * (best[2] @ (S / Ssum).T)
        print(f'  混合式平滑 λ={lam}: {f1_at5(top5(sc), y_va, gold):.4f}', flush=True)


if __name__ == '__main__':
    main()