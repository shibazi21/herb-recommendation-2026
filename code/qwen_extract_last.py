"""提取 Qwen2.5-0.5B 对每条处方提示的最后一个非 padding token 表示。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from fusion_rec import load_dataset  # noqa: E402


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models" / "qwen2.5-0.5b")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "qwen_embeddings")
    args = ap.parse_args()
    ds = load_dataset(args.data_dir)
    ids = sorted(ds.symptoms)
    texts = ["症状：" + "、".join(ds.symptom_names[s] for s in ds.symptoms[u]) + "。请推荐中药。"
             for u in ids]
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, padding_side="right")
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), local_files_only=True, torch_dtype=torch.bfloat16, use_kernels=False
    ).to("cuda").eval()
    outs = []
    for start in range(0, len(texts), 256):
        enc = tok(texts[start:start + 256], padding=True, truncation=True, max_length=32, return_tensors="pt")
        mask = enc["attention_mask"].to("cuda")
        h = model.model(input_ids=enc["input_ids"].to("cuda"), attention_mask=mask).last_hidden_state
        last_idx = mask.sum(1) - 1
        last = h[torch.arange(len(last_idx), device="cuda"), last_idx]
        outs.append(last.float().cpu().numpy())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "last.npy", np.concatenate(outs, 0).astype(np.float32))
    print("saved", args.output_dir / "last.npy")


if __name__ == "__main__":
    main()
