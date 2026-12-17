# -*- coding: utf-8 -*-
"""外部知识实验 Ext-1：用《中药大辞典》类主治文本构建「症状 -> 药材」外部先验，
在切块验证集上检验其单独效力与与 v3 融合的增量。

数据来源（GitHub 公开仓库 srx-2000/traditional_Chinese_medicine）：
  yaocai.csv        药材名（含拼音与别名）
  yaocai_zhuzhi.csv 药材 -> 主治 的边
  zhuzhi.csv        主治正文，如「祛风，功毒，杀虫，止痛。用于龋齿牙痛，疮疡肿毒，乳痈，瘰疬…」
做法：把我们的 390 个症状名当作术语，在药材的主治正文里做子串匹配，
      得到 390x805 的匹配计数矩阵，再按 IDF 加权做 BM25-lite 打分。
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from fusion_rec import (N_HERB, N_SYMPTOM, SymptomHerbPrior, bag_of_symptoms, f1_at5,
                        load_dataset, multilabel, row_zscore, top5)

DATA = Path(r'C:\zy\WEB\Herb_Recommendation_2026\data')
EXT = Path(r'C:\zy\WEB\ext\tcm_srx\traditional_Chinese_medicine-master')
RES = Path(r'C:\zy\WEB\herb_fusion\result')


def block_split(ids, ratio=0.2):
    ids = sorted(ids)
    n_val = int(round(len(ids) * ratio))
    return ids[:-n_val], ids[-n_val:]


def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return [{k.lstrip('\ufeff'): v for k, v in r.items()} for r in csv.DictReader(f)]


def load_ext():
    """返回 390x805 的症状-药材匹配计数矩阵。"""
    items = {}
    with open(DATA / 'items.csv', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            items[r['herb_name'].strip()] = int(r['item_id'])
    syms = {}
    with open(DATA / 'symptoms.csv', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            syms[r['symptom_name'].strip()] = int(r['symptom_id'])

    name2id = {}
    for r in read_csv(EXT / 'yaocai.csv'):
        m = re.match(r'[^\u4e00-\u9fff]*([\u4e00-\u9fff]+)', r.get('yaocai', '') or '')
        if m:
            name2id.setdefault(m.group(1), r['index:ID'])
    zx = {r['index:ID']: r.get('zhuzhi', '') or '' for r in read_csv(EXT / 'zhuzhi.csv')}
    herb2text = {}
    for r in read_csv(EXT / 'yaocai_zhuzhi.csv'):
        t = zx.get(r[':END_ID'])
        if t:
            herb2text.setdefault(r[':START_ID'], []).append(t)

    M = np.zeros((N_SYMPTOM, N_HERB), dtype=np.float32)
    covered = 0
    for hname, hid in name2id.items():
        if hname not in items:
            continue
        texts = herb2text.get(hid)
        if not texts:
            continue
        txt = '，'.join(texts)
        covered += 1
        col = items[hname]
        for sname, sid in syms.items():
            c = txt.count(sname)
            if c:
                M[sid, col] = c
    print(f'外部覆盖药材 {covered}/{N_HERB}，有信号的症状 {int((M.sum(1) > 0).sum())}/{N_SYMPTOM}')
    return M


def ext_score(M, kind='bm25'):
    """把计数矩阵变成打分：binary / bm25。"""
    if kind == 'binary':
        return (M > 0).astype(np.float32)
    df = (M > 0).sum(0).astype(np.float32)          # 每味药被多少症状命中
    idf = np.log((N_SYMPTOM + 1) / (df + 1)).astype(np.float32)
    tf = M / (M + 1.2)
    return tf * idf[None, :]


def main():
    ds = load_dataset(DATA)
    tr, va = block_split(sorted(ds.herbs))
    x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold = y_va.sum(1)
    print(f'train {len(tr)}  val {len(va)}  avg|G| {gold.mean():.2f}', flush=True)

    M = load_ext()
    res = {}

    # 各外部打分单独的样子（症状多热与外部打分相乘 = 取并集后的加和）
    for kind in ('binary', 'bm25'):
        S = ext_score(M, kind)
        sc = x_va @ S          # 症状多热与外部打分相乘 = 取并集后的和
        res[f'ext_{kind}_union'] = f1_at5(top5(sc), y_va, gold)

    # v3 分项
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

    for kind in ('binary', 'bm25'):
        S = ext_score(M, kind)
        z_ext = x_va @ S
        z_ext = row_zscore(np.where(np.abs(z_ext).sum(1, keepdims=True) > 0, z_ext, 1.0))
        for w in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8):
            res[f'v3+{w}ext_{kind}'] = f1_at5(top5(base + w * z_ext), y_va, gold)
        # 只对「外部有信号的症状」加权，其它症状不加
        mask = (M.sum(1) > 0).astype(np.float32)
        have = (x_va * mask[None, :]).sum(1) > 0
        for w in (0.2, 0.5, 0.8, 1.2):
            sc = base + w * z_ext * have[:, None]
            res[f'v3+{w}ext_{kind}_masked'] = f1_at5(top5(sc), y_va, gold)

    # 分桶看一下单症状桶的变化
    n_sym = x_va.sum(1)
    for tag, sel in (('1症状', n_sym == 1), ('2症状', n_sym == 2), ('>=3症状', n_sym >= 3)):
        res[f'bucket_{tag}_v3'] = f1_at5(top5(base[sel]), y_va[sel], gold[sel])

    out = {k: round(float(v), 5) for k, v in res.items()}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    (RES / 'ext1.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
