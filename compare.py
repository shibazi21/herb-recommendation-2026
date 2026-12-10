"""统一对比实验：同一 80/20 划分下比较 热门/统计先验/神经集成/官方双塔基线，输出对比表 JSON。"""
import sys, json, random, time
from pathlib import Path
import numpy as np

REPO = r'D:\zy\WEB\Herb_Recommendation_2026'
sys.path.insert(0, REPO)
sys.path.insert(0, r'D:\zy\WEB\herb_fusion')
from fusion_rec import (load_dataset, bag_of_symptoms, multilabel, split_ids, top5, f1_at5,
                        SymptomHerbPrior, OneHiddenRanker, row_zscore, N_HERB)

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')
FEAT = Path(r'D:\zy\WEB\Herb_Recommendation_2026\features')
OUT = Path(r'D:\zy\WEB\herb_fusion\result')
OUT.mkdir(parents=True, exist_ok=True)

ds = load_dataset(DATA)
tr, va = split_ids(sorted(ds.herbs), 0.2, 2026)
x_tr, y_tr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
x_va, y_va = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
gold = y_va.sum(1)
n_sym = x_va.sum(1)
rows = []


def record(name, scores):
    f1 = f1_at5(top5(scores), y_va, gold)
    detail = {f'{int(k)}症状': round(f1_at5(top5(scores[n_sym == k]), y_va[n_sym == k], gold[n_sym == k]), 4)
              for k in (1, 2) if (n_sym == k).sum() > 50}
    detail['3+症状'] = round(f1_at5(top5(scores[n_sym >= 3]), y_va[n_sym >= 3], gold[n_sym >= 3]), 4)
    rows.append({'method': name, 'f1_at5': round(f1, 5), 'by_symptom_count': detail})
    print(name, round(f1, 5), detail, flush=True)


record('Popularity Top5', np.tile(y_tr.sum(0), (len(va), 1)))
prior = SymptomHerbPrior(0.1, True).fit(x_tr, y_tr)
record('统计先验 (NB+IDF)', prior.score(x_va))

scores = []
t0 = time.time()
for seed in (7, 17, 27):
    m = OneHiddenRanker(x_tr.shape[1], 512, 0.1, 3e-3, 40, 256, seed).fit(x_tr, y_tr)
    s = m.score(x_va)
    record(f'神经分支 seed={seed}', s)
    scores.append(row_zscore(s))
print('3 seeds 训练耗时', round(time.time() - t0), 's')
ens = np.mean(scores, 0)
record('本文模型 (3-seed 集成)', ens)
for lam in (0.2, 0.5, 1.0):
    record(f'先验+神经融合 λ={lam}', row_zscore(prior.score(x_va)) + lam * ens)

# ---- 官方双塔基线（同一划分）
import torch
from data import load_data, load_name_vectors, make_labels, pad_symptoms
from model import HerbRecommender
torch.set_num_threads(4)
torch.manual_seed(2026); np.random.seed(2026)
features, labels, test, herbs, symptoms = load_data(DATA)
tr_s = sorted(tr)
x_tr2 = pad_symptoms(features, tr_s, 'cpu'); x_va2 = pad_symptoms(features, va, 'cpu')
sn_v = load_name_vectors(FEAT / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
hn_v = load_name_vectors(FEAT / 'herb_bge.npz', herbs, 'item_ids', 'herb_names')
model = HerbRecommender(sn_v, hn_v, 32)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.BCEWithLogitsLoss()
rng = np.random.default_rng(2026)
for ep in range(1, 51):
    model.train()
    idx = rng.permutation(len(tr_s))
    for st in range(0, len(idx), 256):
        b = idx[st:st + 256]
        loss = loss_fn(model(x_tr2[torch.as_tensor(b)]),
                       make_labels([tr_s[int(i)] for i in b], labels, len(herbs), 'cpu'))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if ep % 10 == 0:
        model.eval()
        with torch.inference_mode():
            s = model(x_va2).numpy()
        print(f'  two-tower epoch {ep}: {f1_at5(top5(s), y_va, gold):.5f}', flush=True)
model.eval()
with torch.inference_mode():
    s_tt = model(x_va2).numpy()
record('官方双塔基线', s_tt)

(OUT / 'comparison.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
print('已保存', OUT / 'comparison.json')