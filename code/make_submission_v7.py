"""把 v7 各类成员、症状数路由和 2% Qwen-PMI 合成为最终提交 CSV。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from fusion_rec import bag_of_symptoms, load_dataset, top5, write_submission  # noqa: E402


def zactive(raw: np.ndarray) -> np.ndarray:
    active = raw[0] > -1e8
    out = np.full_like(raw, -1e9, dtype=np.float32)
    a = raw[:, active]
    out[:, active] = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    return out


def mean_logits(directory: Path, prefix: str, seeds) -> np.ndarray:
    return np.mean([np.load(directory / f"{prefix}_s{s}_raw.npy") for s in seeds], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--logits-dir", type=Path, default=ROOT / "outputs" / "test_logits")
    ap.add_argument("--pmi", type=Path, default=ROOT / "outputs" / "qwen_pmi" / "raw.npy")
    ap.add_argument("--pmi-weight", type=float, default=0.02)
    ap.add_argument("--qwen-logits-dir", type=Path, default=ROOT / "outputs" / "qwen_last_logits")
    ap.add_argument("--qwen-weight", type=float, default=0.5)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "outputs" / "submission_v13_qwenlast50.csv")
    args = ap.parse_args()
    ds = load_dataset(args.data_dir)
    xte = bag_of_symptoms(ds, ds.test_ids)
    n = xte.sum(1)
    single = n == 1

    base = mean_logits(args.logits_dir, "base_lr1", range(30001, 30007))
    full5 = mean_logits(args.logits_dir, "full", range(20001, 20011))
    full1 = mean_logits(args.logits_dir, "full_lr1", range(30001, 30007))
    cmm5 = mean_logits(args.logits_dir, "cmm", range(20001, 20007))
    cmm1 = mean_logits(args.logits_dir, "cmm_lr1", range(30001, 30007))
    multi = .2 * full5 + .4 * full1 + .3 * cmm5 + .1 * cmm1
    routed = base.copy()
    routed[~single] = multi[~single]

    active = base[0] > -1e8
    zr = zactive(routed)
    pmi = np.load(args.pmi)
    ps = (xte @ pmi) / np.maximum(n[:, None], 1.0)
    ps[:, ~active] = -1e9
    zp = zactive(ps)
    scores = (1.0 - args.pmi_weight) * zr + args.pmi_weight * zp
    if args.qwen_weight > 0:
        qwen = np.mean([
            np.load(args.qwen_logits_dir / f"qwen_last_s{s}_raw.npy") for s in range(1, 7)
        ], axis=0)
        zq = zactive(qwen)
        scores = (1.0 - args.qwen_weight) * scores + args.qwen_weight * zq
    recs = top5(scores)
    preds = {uid: recs[i].tolist() for i, uid in enumerate(ds.test_ids)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_submission(args.output, preds)
    print(f"已写出 {args.output}：{len(preds)} 条，PMI={args.pmi_weight}，Qwen={args.qwen_weight}")


if __name__ == "__main__":
    main()
