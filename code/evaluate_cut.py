from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_rec import N_HERB, N_SYMPTOM, bag_of_symptoms, load_dataset, multilabel, row_zscore  # noqa: E402

OUT = ROOT / "outputs" / "cut_scores"
OUT.mkdir(parents=True, exist_ok=True)


def f1_at5(scores, y, gold):
    ix = np.argpartition(-scores, 5, axis=1)[:, :5]
    hits = np.take_along_axis(y, ix, axis=1).sum(1)
    return float((2 * hits / (5 + gold)).mean())


def metrics(scores, x, y, gold):
    ns = x.sum(1)
    out = {"all": f1_at5(scores, y, gold), "single": f1_at5(scores[ns == 1], y[ns == 1], gold[ns == 1]),
           "multi": f1_at5(scores[ns > 1], y[ns > 1], gold[ns > 1])}
    return {k: round(v, 6) for k, v in out.items()}


def zrow(scores):
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)


def zactive(raw, active):
    out = np.full_like(raw, -1e9, dtype=np.float32)
    a = raw[:, active]
    out[:, active] = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    return out


def prior_blocks(x_tr, y_tr, x_q, alpha=.1, vote_mode="binary"):
    cnt = x_tr.T @ y_tr
    ns = x_tr.sum(0)
    p = (cnt + alpha) / (ns[:, None] + alpha * N_HERB)
    cond = x_q @ p
    pop = np.log((y_tr.sum(0) + 0.5) / (len(x_tr) + 0.5)).astype(np.float32)
    pop = (pop - pop.mean()) / (pop.std() + 1e-9)
    pops = np.tile(pop, (len(x_q), 1)).astype(np.float32)
    # Max/min pooling over observed symptoms; unseen symptoms use the global prior row.
    p_eff = p.copy()
    unseen = ns == 0
    p_eff[unseen] = (y_tr.sum(0) + 0.5) / (len(x_tr) + 0.5)
    maxp = np.zeros_like(cond, dtype=np.float32)
    minp = np.zeros_like(cond, dtype=np.float32)
    vote = np.zeros_like(cond, dtype=np.float32)
    top10 = np.argpartition(-p_eff, 10, axis=1)[:, :10]
    vote_table = np.zeros_like(p, dtype=np.float32)
    for s in range(N_SYMPTOM):
        if vote_mode == "binary":
            vote_table[s, top10[s]] = 1.0 / 10.0
        else:
            vals = p_eff[s, top10[s]]
            vote_table[s, top10[s]] = vals / max(float(vals.sum()), 1e-9)
    for i, row in enumerate(x_q):
        ss = np.flatnonzero(row)
        if len(ss) == 0:
            maxp[i] = p_eff.mean(0); minp[i] = p_eff.mean(0); vote[i] = 1.0 / N_HERB
            continue
        vals = p_eff[ss]
        mx, mn = vals.max(0), vals.min(0)
        maxp[i] = mx / (mx.sum() + 1e-9)
        minp[i] = mn / (mn.sum() + 1e-9)
        vote[i] = vote_table[ss].mean(0)
    return {
        "cond": cond.astype(np.float32), "pop": pops, "maxp": maxp, "minp": minp,
        "vote10": vote, "p": p.astype(np.float32),
    }


def count_one_hot(x, bins=10):
    c = np.minimum(x.sum(1).astype(int) - 1, bins - 1)
    z = np.zeros((len(x), bins), np.float32)
    z[np.arange(len(x)), c] = 1.0
    return z


class V6Model(nn.Module):
    def __init__(self, d_static, hidden=256, dropout=.15, use_x_skip=False):
        super().__init__()
        self.sid_emb = nn.Embedding(N_SYMPTOM, 64)
        nn.init.normal_(self.sid_emb.weight, 0, 0.02)
        d_in = d_static + 64
        self.use_skip = use_x_skip
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, N_HERB),
        )
        if use_x_skip:
            self.skip = nn.Linear(N_SYMPTOM, N_HERB)
            nn.init.zeros_(self.skip.weight); nn.init.zeros_(self.skip.bias)

    def forward(self, x, static):
        cnt = x.sum(1, keepdim=True).clamp_min(1.0)
        emb = (x @ self.sid_emb.weight) / cnt
        h = torch.cat([emb, static], dim=1)
        out = self.net(h)
        if self.use_skip:
            out = out + self.skip(x)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v6")
    ap.add_argument("--split", choices=["block80", "block75"], default="block80")
    ap.add_argument("--variant", choices=["base", "maxp", "count_maxp", "count_maxp_minp", "full"], default="base")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=.15)
    ap.add_argument("--loss", choices=["bce", "weighted_bce", "wsoftmax"], default="bce")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip", action="store_true")
    ap.add_argument("--alpha", type=float, default=.1)
    ap.add_argument("--sched", choices=["cosine", "none"], default="cosine")
    ap.add_argument("--vote-mode", choices=["binary", "share"], default="binary")
    ap.add_argument("--no-mask-never", action="store_true")
    ap.add_argument("--renorm-bge", action="store_true")
    ap.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    ap.add_argument("--multi-weight", type=float, default=1.0)
    ap.add_argument("--train-multi-only", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--features-dir", type=Path, default=ROOT / "features")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ds = load_dataset(args.data_dir)
    ids = sorted(ds.herbs)
    if args.split == "block80":
        nv = int(round(len(ids) * .2))
    else:
        nv = int(round(len(ids) * .25))
    tr, va = ids[:-nv], ids[-nv:]
    xtr, ytr = bag_of_symptoms(ds, tr), multilabel(tr, ds.herbs)
    xva, yva = bag_of_symptoms(ds, va), multilabel(va, ds.herbs)
    gold_val = yva.sum(1); gold_tr = ytr.sum(1)
    bge = np.load(args.features_dir / "symptom_bge.npz")["vectors"].astype(np.float32)
    bge /= np.maximum(np.linalg.norm(bge, axis=1, keepdims=True), 1e-9)
    btr, bva = xtr @ bge, xva @ bge
    if args.renorm_bge:
        btr /= np.maximum(np.linalg.norm(btr, axis=1, keepdims=True), 1e-9)
        bva /= np.maximum(np.linalg.norm(bva, axis=1, keepdims=True), 1e-9)
    ptr = prior_blocks(xtr, ytr, xtr, args.alpha, args.vote_mode)
    pva = prior_blocks(xtr, ytr, xva, args.alpha, args.vote_mode)
    blocks_tr = [btr, ptr["cond"], ptr["pop"]]
    blocks_va = [bva, pva["cond"], pva["pop"]]
    if args.variant in ("maxp", "count_maxp", "count_maxp_minp", "full"):
        blocks_tr.append(ptr["maxp"]); blocks_va.append(pva["maxp"])
    if args.variant in ("count_maxp_minp", "full"):
        blocks_tr.append(ptr["minp"]); blocks_va.append(pva["minp"])
    if args.variant == "full":
        blocks_tr.append(ptr["vote10"]); blocks_va.append(pva["vote10"])
    if args.variant != "base":
        blocks_tr.append(count_one_hot(xtr)); blocks_va.append(count_one_hot(xva))
    st_tr = np.concatenate(blocks_tr, 1).astype(np.float32)
    st_va = np.concatenate(blocks_va, 1).astype(np.float32)
    xd_tr, xd_va = torch.from_numpy(xtr).to("cuda"), torch.from_numpy(xva).to("cuda")
    sd_tr, sd_va = torch.from_numpy(st_tr).to("cuda"), torch.from_numpy(st_va).to("cuda")
    yd_tr = torch.from_numpy(ytr).to("cuda")
    if args.train_multi_only:
        keep = torch.from_numpy(xtr.sum(1) > 1).to("cuda")
        xd_tr, sd_tr, yd_tr = xd_tr[keep], sd_tr[keep], yd_tr[keep]
    active_mask = ytr.sum(0) > 0
    inactive = torch.from_numpy(~active_mask).to("cuda")
    if args.train_multi_only:
        gold_tr = gold_tr[xtr.sum(1) > 1]
    w_metric = (2.0 / (5.0 + gold_tr)).astype(np.float32)
    w_metric /= w_metric.mean()
    wm_tr = torch.from_numpy(w_metric).to("cuda")
    model = V6Model(st_tr.shape[1], args.hidden, args.dropout, args.skip).to("cuda")
    opt_cls = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    opt = opt_cls(model.parameters(), lr=args.lr, weight_decay=1e-4 if args.optimizer == "adamw" else 0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(args.seed); history = []; best = (-1, -1, None); t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); n_train = len(xd_tr); order = rng.permutation(n_train); loss_sum = 0.0
        for st in range(0, len(order), args.batch_size):
            idx = order[st:st + args.batch_size]
            xb, sb, yb = xd_tr[idx], sd_tr[idx], yd_tr[idx]
            opt.zero_grad(set_to_none=True); z = model(xb, sb)
            if not args.no_mask_never:
                z = z.masked_fill(inactive.unsqueeze(0), -1e9)
            if args.loss == "bce":
                if args.multi_weight == 1.0:
                    loss = F.binary_cross_entropy_with_logits(z, yb)
                else:
                    per = F.binary_cross_entropy_with_logits(z, yb, reduction="none").mean(1)
                    mw = torch.where(xb.sum(1) > 1, args.multi_weight, 1.0)
                    loss = (per * mw).sum() / mw.sum()
            elif args.loss == "weighted_bce":
                per = F.binary_cross_entropy_with_logits(z, yb, reduction="none").mean(1)
                loss = (per * wm_tr[idx]).mean()
            else:
                logq = F.log_softmax(z, dim=1)
                target = yb / yb.sum(1, keepdim=True).clamp_min(1.0)
                loss = (-(target * logq).sum(1) * wm_tr[idx]).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); loss_sum += float(loss.item()) * len(idx)
        if args.sched == "cosine":
            sched.step()
        model.eval()
        with torch.inference_mode():
            raw = []
            for st in range(0, len(va), 1024):
                raw.append(model(xd_va[st:st + 1024], sd_va[st:st + 1024]).float().cpu().numpy())
        raw = np.concatenate(raw, 0)
        if not args.no_mask_never:
            raw[:, ~active_mask] = -1e9
        sc = raw.astype(np.float32); mel = metrics(sc, xva, yva, gold_val)
        history.append({"epoch": ep, "loss": loss_sum / n_train, **mel})
        if ep == 1 or ep % 3 == 0 or ep == args.epochs or mel["all"] > best[0]:
            print(f"ep {ep:02d} loss {loss_sum/n_train:.5f} F1 {mel['all']:.6f} "
                  f"single {mel['single']:.4f} multi {mel['multi']:.4f} t={time.time()-t0:.0f}s", flush=True)
        if mel["all"] > best[0]:
            best = (mel["all"], ep, raw.astype(np.float32))
        np.save(OUT / f"{args.tag}_last_raw.npy", raw.astype(np.float32))
        np.save(OUT / f"{args.tag}_last_z.npy", zactive(raw, active_mask))
    np.save(OUT / f"{args.tag}_best_raw.npy", best[2])
    np.save(OUT / f"{args.tag}_best_z.npy", zactive(best[2], active_mask))
    summary = {"tag": args.tag, "best_all": best[0], "best_epoch": best[1], "args": vars(args), "history": history,
               "elapsed": round(time.time() - t0, 1)}
    (OUT / f"{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BEST", best[0], "epoch", best[1], "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
