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


def _empty(target: str) -> Dataset:
    cols = {"sft": ["messages"], "dpo": ["prompt", "chosen", "rejected"],
            "grpo": ["prompt", "ground_truth", "verifier_type"]}[target]
    return Dataset.from_dict({c: [] for c in cols})


def build_gold_parquet(silver_dir: Path, target: str, gold_file: Path) -> Dict[str, Any]:
    if target not in ("sft", "dpo", "grpo"):
        raise ValueError(f"Unsupported target: {target}")
    gold_file.parent.mkdir(parents=True, exist_ok=True)

    if not any(Path(silver_dir).glob("*.parquet")):      # 정제 단계에서 전부 탈락한 경우
        _empty(target).to_parquet(str(gold_file))
        return {"target": target, "input_rows": 0, "invalid_rows": 0, "output_rows": 0, "gold_file": str(gold_file)}

    ds = load_dataset("parquet", data_dir=str(silver_dir), split="train")
    records, invalid = [], 0

    for raw in ds:                                         # 루프 하나로 합침 (이전에는 is_valid 검사가 아무 효과 없었음)
        row = _flatten_metadata(raw)
        if row.get("is_valid") is False:
            invalid += 1
            continue
        if target == "sft":
            msgs = row.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                records.append({"messages": msgs})
        elif target == "dpo":
            p, c, r = str(row.get("prompt", "")).strip(), str(row.get("chosen", "")).strip(), str(row.get("rejected", "")).strip()
            if p and c and r and c != r:
                records.append({"prompt": p, "chosen": c, "rejected": r})
        else:
            p, gt = str(row.get("prompt", "")).strip(), str(row.get("ground_truth", "")).strip()
            if p and gt:
                records.append({"prompt": p, "ground_truth": gt, "verifier_type": str(row.get("verifier_type", "exact_match"))})

    (Dataset.from_list(records) if records else _empty(target)).to_parquet(str(gold_file))
    return {"target": target, "input_rows": len(ds), "invalid_rows": invalid,
            "output_rows": len(records), "gold_file": str(gold_file)}