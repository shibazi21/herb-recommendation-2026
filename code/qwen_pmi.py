from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_rec import N_HERB, load_dataset, row_zscore  # noqa: E402

_ap = argparse.ArgumentParser()
_ap.add_argument("--model-dir", default=str(ROOT / "models" / "qwen2.5-0.5b"))
_ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "qwen_pmi"))
_ap.add_argument("--data-dir", default=str(ROOT / "data"))
_args = _ap.parse_args()
MODEL_DIR = Path(_args.model_dir)
OUT = Path(_args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def score_prefix(model, tok, prefix: str, herb_ids: list[list[int]], hmax: int, batch=256):
    pids = tok(prefix, add_special_tokens=True, return_tensors="pt")["input_ids"][0].tolist()
    P = len(pids)
    out = np.zeros(len(herb_ids), dtype=np.float32)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for st in range(0, len(herb_ids), batch):
        rows = herb_ids[st:st + batch]
        ids = torch.full((len(rows), P + hmax), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((len(rows), P + hmax), dtype=torch.long, device="cuda")
        ids[:, :P] = torch.tensor(pids, device="cuda")
        mask[:, :P] = 1
        for j, hids in enumerate(rows):
            ids[j, P:P + len(hids)] = torch.tensor(hids, device="cuda")
            mask[j, P:P + len(hids)] = 1
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        for jth in range(hmax):
            active = [j for j, hids in enumerate(rows) if jth < len(hids)]
            if not active:
                break
            pred = logits[active, P + jth - 1, :].float()
            log_norm = torch.logsumexp(pred, dim=-1)
            targets = torch.tensor([rows[j][jth] for j in active], device="cuda")
            vals = pred.gather(1, targets[:, None])[:, 0] - log_norm
            out[np.array([st + j for j in active])] += vals.cpu().numpy()
    return out


def main():
    ds = load_dataset(Path(_args.data_dir))
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    herb_ids = [tok(name, add_special_tokens=False).input_ids for name in ds.herb_names]
    hmax = max(len(x) for x in herb_ids)
    print("hmax", hmax, "max herb tokens", [(ds.herb_names[i], len(x)) for i, x in enumerate(herb_ids) if len(x) == hmax][:5], flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), local_files_only=True, dtype=torch.bfloat16, use_kernels=False
    ).to("cuda").eval()
    base_prefix = "症状：。推荐中药："
    base = score_prefix(model, tok, base_prefix, herb_ids, hmax)
    print("base logp mean", float(base.mean()), "range", float(base.min()), float(base.max()), flush=True)
    mat = np.zeros((len(ds.symptom_names), N_HERB), dtype=np.float32)
    t0 = time.time()
    for i, name in enumerate(ds.symptom_names):
        ll = score_prefix(model, tok, f"症状：{name}。推荐中药：", herb_ids, hmax)
        mat[i] = ll - base
        if i % 20 == 0:
            top = np.argsort(-mat[i])[:5]
            print(i, name, [(ds.herb_names[j], round(float(mat[i, j]), 2)) for j in top],
                  "elapsed", round(time.time() - t0, 1), flush=True)
    np.save(OUT / "raw.npy", mat)
    np.save(OUT / "z.npy", row_zscore(mat).astype(np.float32))
    print("done", mat.shape, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
