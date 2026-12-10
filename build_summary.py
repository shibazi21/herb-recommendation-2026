"""汇总报告中用到的全部数字，写入 result/summary.json，供绘图与写作使用。"""
import sys, json, collections
from pathlib import Path
import numpy as np

sys.path.insert(0, r'D:\zy\WEB\herb_fusion')
from fusion_rec import load_dataset

DATA = Path(r'D:\zy\WEB\Herb_Recommendation_2026\data')
OUT = Path(r'D:\zy\WEB\herb_fusion\result')
ds = load_dataset(DATA)

counts = collections.Counter(len(ds.symptoms[u]) for u in ds.herbs)
counts_test = collections.Counter(len(ds.symptoms[u]) for u in ds.test_ids)
keys = ['1', '2', '3', '4', '5', '6+']
train_dist = [counts.get(i, 0) if k != '6+' else sum(v for kk, v in counts.items() if kk >= 6) for i, k in enumerate(keys)]
test_dist = [counts_test.get(i, 0) if k != '6+' else sum(v for kk, v in counts_test.items() if kk >= 6) for i, k in enumerate(keys)]
freq = collections.Counter(h for u in ds.herbs for h in ds.herbs[u])
freq_sorted = sorted(freq.values(), reverse=True)
gold_len = [len(v) for v in ds.herbs.values()]

summary = {
    'data': {
        'n_train': len(ds.herbs), 'n_test': len(ds.test_ids),
        'n_herb': len(ds.herb_names), 'n_symptom': len(ds.symptom_names),
        'n_interaction': sum(len(v) for v in ds.herbs.values()),
        'symptom_count_keys': keys,
        'symptom_count_train': train_dist, 'symptom_count_test': test_dist,
        'single_symptom_ratio': round(counts.get(1, 0) / len(ds.herbs), 4),
        'avg_gold_len': round(float(np.mean(gold_len)), 3),
        'max_gold_len': max(gold_len),
        'herbs_never_used': sum(1 for i in range(len(ds.herb_names)) if i not in freq),
        'herbs_lt5': sum(1 for i in range(len(ds.herb_names)) if freq.get(i, 0) < 5),
        'herb_freq_top10': [[ds.herb_names[h], c] for h, c in freq.most_common(10)],
        'herb_freq_sorted': freq_sorted,
    },
    'split': {'train': 21610, 'val': 5402, 'seed': 2026, 'ratio': 0.2},
    'methods': [
        {'short': '热门Top5', 'name': '热门 Top-5（按训练集药材频次）', 'f1_at5': 0.1745,
         'by_symptom_count': {'1 症状': 0.1666, '2 症状': 0.196, '≥3 症状': 0.1882}},
        {'short': '官方双塔', 'name': '官方双塔基线（ID+名称向量，BCE，50 轮）', 'f1_at5': 0.21448,
         'by_symptom_count': {'1 症状': 0.2087, '2 症状': 0.2331, '≥3 症状': 0.2197}},
        {'short': '统计先验', 'name': '症状-药物条件概率 + IDF（无参数）', 'f1_at5': 0.22825,
         'by_symptom_count': {'1 症状': 0.2221, '2 症状': 0.2447, '≥3 症状': 0.2394}},
        {'short': '本文(3seed)', 'name': '本文模型（3 个随机种子集成）', 'f1_at5': 0.23809,
         'by_symptom_count': {'1 症状': 0.2219, '2 症状': 0.2587, '≥3 症状': 0.2969}},
        {'short': '本文(5seed)', 'name': '本文模型（5 个随机种子集成，提交版本）', 'f1_at5': None},
    ],
    'fusion': {'0.2': 0.22955, '0.5': 0.23145, '1.0': 0.23362},
    'notes': {
        'neural_seeds': [0.23463, 0.23296, 0.23694],
        'two_tower_epoch50': 0.21448,
        'listwise_softmax': 0.23593,
        'residual_prior': 0.23682,
        'bge_smoothing_best': 0.22773,
        'herb_propagation_best': 0.22799,
        'popularity_platform_reference': 0.17427,
    },
}
summary['ablation'] = json.loads((OUT / 'ablation.json').read_text(encoding='utf-8'))
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps({k: v for k, v in summary.items() if k != 'data'}, indent=1, ensure_ascii=False)[:1500])
print('数据概览:', {k: summary['data'][k] for k in ('n_train', 'n_test', 'single_symptom_ratio', 'avg_gold_len')})