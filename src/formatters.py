from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
from datasets import Dataset, load_dataset

def _flatten_metadata(row: Dict[str, Any]) -> Dict[str, Any]:
    meta = row.get("metadata") or {}
    merged = dict(row)
    if isinstance(meta, dict):
        for k, v in meta.items():
            if k not in merged or merged[k] is None:
                merged[k] = v
    return merged

def build_gold_parquet(silver_dir: Path, target: str, gold_file: Path) -> Dict[str, Any]:
    
    gold_file.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("parquet", data_dir=str(silver_dir), split="train")
    records = []

    for raw in ds:
        row = _flatten_metadata(raw)
        if row.get("is_valid") is False:
            continue

    for raw in ds:
        row = _flatten_metadata(raw)
        if target == "sft":
            msgs = row.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                records.append({"messages": msgs})
        elif target == "dpo":
            p, c, r = str(row.get("prompt", "")).strip(), str(row.get("chosen", "")).strip(), str(row.get("rejected", "")).strip()
            if p and c and r and c != r:
                records.append({"prompt": p, "chosen": c, "rejected": r})
        elif target == "grpo":
            p, gt = str(row.get("prompt", "")).strip(), str(row.get("ground_truth", "")).strip()
            if p and gt:
                records.append({"prompt": p, "ground_truth": gt, "verifier_type": str(row.get("verifier_type", "exact_match"))})
        else:
            raise ValueError(f"Unsupported target: {target}")

    (Dataset.from_list(records) if records else Dataset.from_dict({})).to_parquet(str(gold_file))
    return {"target": target, "input_rows": len(ds), "output_rows": len(records), "gold_file": str(gold_file)}
