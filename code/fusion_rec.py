"""中药处方 Top-5 推荐：多热症状编码 + 单隐层非线性打分 + 多随机种子集成。

主模型（EnsembleRanker）：
    症状集合 S → 多热向量 x ∈ {0,1}^390
    → 全连接隐层 ReLU（512 维，dropout 0.1）
    → 输出层得到 805 味中药的打分
    → 5 个随机种子打分做 z-score 归一后平均，取 Top-5

对照分支（可单独训练，用于消融）：
    SymptomHerbPrior：症状→药物条件概率表 P(h|s)，按症状 IDF 加权累加。

运行：
    python fusion_rec.py --mode holdout     # 划分验证集，输出各分支 F1@5 与融合曲线
    python fusion_rec.py --mode final       # 全量训练，生成 result/submission.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

N_HERB = 805
N_SYMPTOM = 390


# ---------------------------------------------------------------- 数据读取
def read_csv(path: Path, columns: list[str]) -> list[dict]:
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != columns:
            raise ValueError(f'{path}: 表头应为 {columns}')
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{path}: 文件为空或列数错误')
    return rows


@dataclass
class Dataset:
    symptoms: dict[int, list[int]]     # 每条记录的症状集合
    herbs: dict[int, list[int]]        # 训练记录的正例药物
    test_ids: list[int]
    herb_names: list[str]
    symptom_names: list[str]
    _x_cache: dict = field(default_factory=dict)


def load_dataset(directory: Path) -> Dataset:
    directory = Path(directory)
    herb_names = [r['herb_name'] for r in
                  sorted(read_csv(directory / 'items.csv', ['item_id', 'herb_name']),
                         key=lambda r: int(r['item_id']))]
    symptom_names = [r['symptom_name'] for r in
                     sorted(read_csv(directory / 'symptoms.csv', ['symptom_id', 'symptom_name']),
                            key=lambda r: int(r['symptom_id']))]

    symptoms = {int(r['user_id']): json.loads(r['symptom_ids'])
                for r in read_csv(directory / 'user_features.csv', ['user_id', 'symptom_ids'])}
    test_ids = []
    for row in read_csv(directory / 'test.csv', ['user_id', 'symptom_ids']):
        uid = int(row['user_id'])
        if symptoms.get(uid) != json.loads(row['symptom_ids']):
            raise ValueError(f'test.csv 与 user_features.csv 症状不一致: {uid}')
        test_ids.append(uid)

    herbs = defaultdict(list)
    for row in read_csv(directory / 'train_interactions.csv', ['user_id', 'item_id']):
        herbs[int(row['user_id'])].append(int(row['item_id']))
    herbs = {u: sorted(v) for u, v in herbs.items()}
    if not herbs:
        raise ValueError('训练集为空')
    return Dataset(dict(symptoms), herbs, test_ids, herb_names, symptom_names)


def multilabel(ids: list[int], label: dict[int, list[int]]) -> np.ndarray:
    y = np.zeros((len(ids), N_HERB), dtype=np.float32)
    for i, uid in enumerate(ids):
        y[i, label[uid]] = 1.0
    return y


def bag_of_symptoms(dataset: Dataset, ids: list[int], n_symptom: int = N_SYMPTOM) -> np.ndarray:
    x = np.zeros((len(ids), n_symptom), dtype=np.float32)
    for i, uid in enumerate(ids):
        for s in dataset.symptoms[uid]:
            x[i, s] = 1.0
    return x


# ---------------------------------------------------------------- 统计先验分支（对照）
class SymptomHerbPrior:
    """症状→药物条件概率表 P(h|s) 的对数，按症状 IDF 加权累加。"""

    def __init__(self, alpha: float = 0.1, idf: bool = True):
        self.alpha, self.use_idf = alpha, idf
        self.table: np.ndarray | None = None
        self.weight: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> 'SymptomHerbPrior':
        counts = x.T @ y
        n_sym = x.sum(0)
        n_rec = x.shape[0]
        # 加一平滑：给未共现的 (s, h) 留出概率质量，避免 log 0
        prob = (counts + self.alpha) / (n_sym[:, None] + self.alpha * N_HERB)
        self.table = np.log(prob).astype(np.float32)
        self.weight = (np.log(1.0 + n_rec / np.maximum(n_sym, 1.0)).astype(np.float32)
                       if self.use_idf else np.ones(N_SYMPTOM, dtype=np.float32))
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return x @ (self.table * self.weight[:, None])


# ---------------------------------------------------------------- 神经分支（主模型）
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class OneHiddenRanker:
    """多热症状 → 隐层 → 805 维打分；BCE 损失、Adam 优化，纯 NumPy 实现。"""

    def __init__(self, d_in: int, d_hidden: int = 512, dropout: float = 0.1,
                 lr: float = 3e-3, epochs: int = 40, batch_size: int = 256,
                 seed: int = 0, l2: float = 1e-5):
        self.d_in, self.d_hidden = d_in, d_hidden
        self.dropout, self.lr, self.epochs = dropout, lr, epochs
        self.batch_size, self.seed, self.l2 = batch_size, seed, l2
        self.params: dict[str, np.ndarray] = {}
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._t = 0

    def _init(self):
        rng = np.random.default_rng(self.seed)
        self.params = {
            'W1': rng.normal(0, math.sqrt(2 / self.d_in), (self.d_in, self.d_hidden)).astype(np.float32),
            'b1': np.zeros(self.d_hidden, np.float32),
            'W2': rng.normal(0, math.sqrt(2 / self.d_hidden), (self.d_hidden, N_HERB)).astype(np.float32),
            'b2': np.zeros(N_HERB, np.float32),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def _forward(self, x, training=False):
        pre = x @ self.params['W1'] + self.params['b1']
        h = np.maximum(pre, 0)
        mask = None
        if training and self.dropout:
            mask = (np.random.random(h.shape) > self.dropout).astype(np.float32) / (1 - self.dropout)
            h = h * mask
        return h @ self.params['W2'] + self.params['b2'], pre, h, mask

    def fit(self, x, y, verbose=False):
        self._init()
        rng = np.random.default_rng(self.seed + 1)
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                xb, yb = x[batch], y[batch]
                logits, pre, h, mask = self._forward(xb, training=True)
                p = _sigmoid(logits)
                loss_sum += float(-(yb * np.log(p + 1e-9) +
                                    (1 - yb) * np.log(1 - p + 1e-9)).mean()) * len(batch)
                grad = (p - yb) / len(batch)          # BCE + sigmoid 的梯度
                grad_W2 = h.T @ grad + self.l2 * self.params['W2']
                grad_b2 = grad.sum(0)
                g = grad @ self.params['W2'].T
                if mask is not None:
                    g *= mask
                g *= (pre > 0)                        # ReLU 反传
                self._adam({'W1': xb.T @ g + self.l2 * self.params['W1'], 'b1': g.sum(0),
                            'W2': grad_W2, 'b2': grad_b2})
            if verbose and epoch % 10 == 0:
                print(f'  epoch {epoch} loss {loss_sum / len(x):.5f}', flush=True)
        return self

    def _adam(self, grads):
        self._t += 1
        for key, grad in grads.items():
            m, v, p = self._m[key], self._v[key], self.params[key]
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad * grad
            p -= self.lr * (m / (1 - 0.9 ** self._t)) / (np.sqrt(v / (1 - 0.999 ** self._t)) + 1e-8)

    def score(self, x, batch_size=2048):
        out = [self._forward(x[i:i + batch_size])[0] for i in range(0, len(x), batch_size)]
        return np.concatenate(out, 0)


def row_zscore(scores: np.ndarray) -> np.ndarray:
    """行内标准化：消除不同模型打分尺度差异，便于集成与融合。"""
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)


class EnsembleRanker:
    """多随机种子的单隐层打分器集成，输出归一化后的平均打分。"""

    def __init__(self, hidden=512, dropout=0.1, lr=3e-3, epochs=40, seeds=(7, 17, 27, 37, 47)):
        self.hidden, self.dropout, self.lr, self.epochs = hidden, dropout, lr, epochs
        self.seeds = tuple(seeds)
        self.models: list[OneHiddenRanker] = []

    def fit(self, x, y, verbose=False):
        self.models = []
        for seed in self.seeds:
            model = OneHiddenRanker(x.shape[1], self.hidden, self.dropout,
                                    self.lr, self.epochs, 256, seed)
            model.fit(x, y, verbose=verbose)
            self.models.append(model)
            if verbose:
                print(f'  seed={seed} 完成', flush=True)
        return self

    def score(self, x) -> np.ndarray:
        return np.mean([row_zscore(m.score(x)) for m in self.models], 0)


# ---------------------------------------------------------------- 评估与输出
def top5(scores: np.ndarray) -> np.ndarray:
    """按得分降序取前 5；同分时 ID 升序（argsort 稳定排序保证）。"""
    return np.argsort(-scores, axis=1, kind='stable')[:, :5]


def f1_at5(recs: np.ndarray, y: np.ndarray, gold_len: np.ndarray) -> float:
    """逐记录 F1@5 = 2h/(5+|G|) 的宏平均。"""
    hits = np.take_along_axis(y, recs, axis=1).sum(1)
    return float((2.0 * hits / (5.0 + gold_len)).mean())


def split_ids(train_ids: list[int], ratio: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(train_ids))
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * ratio)))
    return sorted(ids[n_val:].tolist()), sorted(ids[:n_val].tolist())


def write_submission(path: Path, preds: dict[int, list[int]]):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for uid, items in preds.items():
            if len(items) != 5 or len(set(items)) != 5:
                raise ValueError('每条记录必须推荐 5 个不同中药')
            writer.writerow([uid, json.dumps(items, separators=(',', ':'))])


def main():
    parser = argparse.ArgumentParser(description='多热症状编码 + 单隐层打分集成的中药 Top-5 推荐')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'result')
    parser.add_argument('--mode', choices=['holdout', 'final'], default='final')
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--seeds', type=int, nargs='+', default=[7, 17, 27, 37, 47])
    args = parser.parse_args()

    dataset = load_dataset(args.data_dir)
    train_ids = sorted(dataset.herbs)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == 'holdout':
        tr, va = split_ids(train_ids, args.val_ratio, args.seed)
        x_tr, y_tr = bag_of_symptoms(dataset, tr), multilabel(tr, dataset.herbs)
        x_va, y_va = bag_of_symptoms(dataset, va), multilabel(va, dataset.herbs)
        gold = y_va.sum(1)
        prior = SymptomHerbPrior(args.alpha, True).fit(x_tr, y_tr)
        model = EnsembleRanker(args.hidden, args.dropout, 3e-3, args.epochs,
                               tuple(args.seeds)).fit(x_tr, y_tr, verbose=True)
        stat, neural = row_zscore(prior.score(x_va)), model.score(x_va)
        result = {'train': len(tr), 'val': len(va),
                  'popularity': f1_at5(top5(np.tile(y_tr.sum(0), (len(va), 1))), y_va, gold),
                  'prior_only': f1_at5(top5(stat), y_va, gold),
                  'ensemble': f1_at5(top5(neural), y_va, gold)}
        for lam in (0.2, 0.5, 1.0):
            result[f'prior+{lam}*neural'] = f1_at5(top5(stat + lam * neural), y_va, gold)
        (out_dir / 'holdout_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    x_all, y_all = bag_of_symptoms(dataset, train_ids), multilabel(train_ids, dataset.herbs)
    model = EnsembleRanker(args.hidden, args.dropout, 3e-3, args.epochs,
                           tuple(args.seeds)).fit(x_all, y_all, verbose=True)
    scores = model.score(bag_of_symptoms(dataset, dataset.test_ids))
    recs = top5(scores)
    preds = {uid: recs[i].tolist() for i, uid in enumerate(dataset.test_ids)}
    write_submission(out_dir / 'submission.csv', preds)
    meta = {'train_records': len(train_ids), 'test_records': len(dataset.test_ids),
            'hidden': args.hidden, 'dropout': args.dropout, 'epochs': args.epochs,
            'seeds': args.seeds}
    (out_dir / 'run_config.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'提交文件已生成: {out_dir / "submission.csv"}（{len(preds)} 条记录）')


if __name__ == '__main__':
    main()