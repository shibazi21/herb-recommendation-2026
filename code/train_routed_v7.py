"""按最终 v7 配置训练全部神经成员并输出测试集原始 logits。

默认调用同目录的 train_component.py；可通过 --only 只跑某一组。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

GROUPS = {
    "base": [("base_lr1", "base", 1e-3, 256, [30001, 30002, 30003, 30004, 30005, 30006])],
    "full5": [("full", "full", 5e-4, 64, list(range(20001, 20011)))],
    "full1": [("full_lr1", "full", 1e-3, 64, list(range(30001, 30007)))],
    "cmm5": [("cmm", "count_maxp_minp", 5e-4, 64, list(range(20001, 20007)))],
    "cmm1": [("cmm_lr1", "count_maxp_minp", 1e-3, 64, list(range(30001, 30007)))],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(GROUPS), nargs="+", default=list(GROUPS))
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--features-dir", type=Path, default=ROOT / "features")
    args = ap.parse_args()
    for group in args.only:
        for prefix, variant, lr, batch, seeds in GROUPS[group]:
            for seed in seeds:
                cmd = [
                    sys.executable, str(HERE / "train_component.py"),
                    "--tag", f"{prefix}_s{seed}", "--variant", variant,
                    "--batch-size", str(batch), "--epochs", "15", "--lr", str(lr),
                    "--dropout", "0.1", "--seed", str(seed),
                    "--data-dir", str(args.data_dir), "--features-dir", str(args.features_dir),
                ]
                print("RUN", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)
    print("全部成员训练完成，logits 位于 outputs/test_logits/")


if __name__ == "__main__":
    main()
