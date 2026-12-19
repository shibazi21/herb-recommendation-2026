from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_rec import N_HERB, bag_of_symptoms, load_dataset, multilabel  # noqa: E402
from evaluate_cut import V6Model, count_one_hot, prior_blocks  # noqa: E402

OUT = ROOT / "outputs" / "test_logits"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v6_final")
    ap.add_argument("--variant", choices=["base", "maxp", "count_maxp", "count_maxp_minp", "full"], default="full")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--alpha", type=float, default=.1)
    ap.add_argument("--vote-mode", choices=["binary", "share"], default="binary")
    ap.add_argument("--sched", choices=["cosine", "none"], default="cosine")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--features-dir", type=Path, default=ROOT / "features")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ds = load_dataset(args.data_dir)
    tr, te = sorted(ds.herbs), ds.test_ids
    xtr, ytr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    xte = bag_of_symptoms(ds, te)
    bge = np.load(args.features_dir / "symptom_bge.npz")["vectors"].astype(np.float32)
    bge /= np.maximum(np.linalg.norm(bge, axis=1, keepdims=True), 1e-9)
    btr, bte = xtr @ bge, xte @ bge
    ptr = prior_blocks(xtr, ytr, xtr, args.alpha, args.vote_mode)
    pte = prior_blocks(xtr, ytr, xte, args.alpha, args.vote_mode)
    bt, bv = [btr, ptr["cond"], ptr["pop"]], [bte, pte["cond"], pte["pop"]]
    if args.variant in ("maxp", "count_maxp", "count_maxp_minp", "full"):
        bt.append(ptr["maxp"]); bv.append(pte["maxp"])
    if args.variant in ("count_maxp_minp", "full"):
        bt.append(ptr["minp"]); bv.append(pte["minp"])
    if args.variant == "full":
        bt.append(ptr["vote10"]); bv.append(pte["vote10"])
    if args.variant != "base":
        bt.append(count_one_hot(xtr)); bv.append(count_one_hot(xte))
    st_tr = np.concatenate(bt, 1).astype(np.float32); st_te = np.concatenate(bv, 1).astype(np.float32)
    xd_tr, xd_te = torch.from_numpy(xtr).to("cuda"), torch.from_numpy(xte).to("cuda")
    sd_tr, sd_te = torch.from_numpy(st_tr).to("cuda"), torch.from_numpy(st_te).to("cuda")
    yd = torch.from_numpy(ytr).to("cuda")
    active = ytr.sum(0) > 0
    inactive = torch.from_numpy(~active).to("cuda")
    model = V6Model(st_tr.shape[1], args.hidden, args.dropout, False).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(args.seed); t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); order = rng.permutation(len(tr)); ls = 0.0
        for st in range(0, len(order), args.batch_size):
            idx = order[st:st + args.batch_size]
            xb, sb, yb = xd_tr[idx], sd_tr[idx], yd[idx]
            opt.zero_grad(set_to_none=True)
            z = model(xb, sb).masked_fill(inactive.unsqueeze(0), -1e9)
            loss = F.binary_cross_entropy_with_logits(z, yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); ls += float(loss.item()) * len(idx)
        if args.sched == "cosine":
            sched.step()
        print(f"ep {ep:02d} loss {ls/len(tr):.5f} elapsed {time.time()-t0:.0f}s", flush=True)
    model.eval()
    with torch.inference_mode():
        out = []
        for st in range(0, len(te), 1024):
            out.append(model(xd_te[st:st+1024], sd_te[st:st+1024]).float().cpu().numpy())
    raw = np.concatenate(out, 0).astype(np.float32)
    raw[:, ~active] = -1e9
    np.save(OUT / f"{args.tag}_raw.npy", raw)
    print("saved", raw.shape, "elapsed", round(time.time()-t0, 1), flush=True)


if __name__ == "__main__":
    main()
