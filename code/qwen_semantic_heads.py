"""训练 6 个 Qwen 最后 token + 症状多热分类头并输出测试集原始 logits。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from fusion_rec import N_HERB, bag_of_symptoms, load_dataset, multilabel  # noqa: E402


class Head(nn.Module):
    def __init__(self, d_in, hidden=512, dropout=.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, N_HERB),
        )

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--embedding", type=Path, default=ROOT / "outputs" / "qwen_embeddings" / "last.npy")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "qwen_last_logits")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 7)))
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    ds = load_dataset(args.data_dir)
    ids, te = sorted(ds.herbs), ds.test_ids
    xtr, xte, ytr = bag_of_symptoms(ds, ids), bag_of_symptoms(ds, te), multilabel(ids, ds.herbs)
    emb = np.load(args.embedding)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    ftr = np.concatenate([emb[ids], xtr], 1).astype(np.float32)
    fte = np.concatenate([emb[te], xte], 1).astype(np.float32)
    X = torch.from_numpy(ftr).to("cuda"); XT = torch.from_numpy(fte).to("cuda")
    Y = torch.from_numpy(ytr).to("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        model = Head(ftr.shape[1]).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        rng = np.random.default_rng(seed)
        for _ in range(args.epochs):
            model.train(); order = torch.as_tensor(rng.permutation(len(X)), device="cuda")
            for st in range(0, len(order), 256):
                idx = order[st:st + 256]
                opt.zero_grad(set_to_none=True)
                z = model(X[idx])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Y[idx])
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            sched.step()
        model.eval()
        with torch.inference_mode():
            out = [model(XT[st:st + 2048]).float().cpu().numpy() for st in range(0, len(XT), 2048)]
        np.save(args.output_dir / f"qwen_last_s{seed}_raw.npy", np.concatenate(out, 0).astype(np.float32))
        print("saved seed", seed)


if __name__ == "__main__":
    main()
