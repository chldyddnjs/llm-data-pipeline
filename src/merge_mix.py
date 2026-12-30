from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import yaml
from datasets import Dataset, concatenate_datasets, load_dataset


def _has_assistant_substring(row: Dict[str, Any], target: str, needle: str) -> bool:
    if target == "sft":
        msgs = row.get("messages") or []
        return any(
            m.get("role") == "assistant" and needle in str(m.get("content", ""))
            for m in msgs
        )
    return needle in str(row.get("text", ""))

def _is_valid_row(row: Dict[str, Any], target: str) -> bool:
    if target == "sft":
        msgs = row.get("messages")
        return (
            isinstance(msgs, list)
            and len(msgs) >= 2
            and all(isinstance(m, dict) and m.get("role") and str(m.get("content", "")).strip() for m in msgs)
        )
    if target == "dpo":
        p, c, r = str(row.get("prompt", "")).strip(), str(row.get("chosen", "")).strip(), str(row.get("rejected", "")).strip()
        return bool(p and c and r and c != r)
    if target == "grpo":
        return bool(str(row.get("prompt", "")).strip() and str(row.get("ground_truth", "")).strip())
    if target == "cpt":
        return bool(str(row.get("text", "")).strip())
    return True


def merge_datasets(config_path: str, base_dir_override: str | None = None) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    target = cfg["target"]
    run_id = cfg["run_id"]
    output_name = cfg.get("output_name", f"mix_{target}")
    seed = int(cfg.get("seed", 42))
    keep_source = bool(cfg.get("keep_source", True))

    base_dir = Path(base_dir_override or cfg.get("base_dir", "./data"))
    gold_dir = base_dir / "gold" / target
    out_file = gold_dir / f"{output_name}.parquet"

    loaded: List[Dataset] = []
    counts: Dict[str, int] = {}

    print(f"=== Merging [{target}] mix: {output_name} (seed={seed}) ===")
    for src in cfg.get("sources", []):
        name = src["name"]
        src_file = Path(src["file"]) if src.get("file") else gold_dir / f"{run_id}_{name}.parquet"
        if not src_file.exists():
            raise FileNotFoundError(f"Missing gold file: {src_file}")

        ds = load_dataset("parquet", data_files=str(src_file), split="train")
        raw_total = len(ds)

        ds = ds.filter(lambda row: _is_valid_row(row, target))
        valid_total = len(ds)

        max_samples = src.get("max_samples")
        cap_contains = src.get("cap_contains")
        cap_ratio = src.get("cap_ratio")

        if cap_contains and cap_ratio is not None and valid_total > 0:
            ds_cap = ds.filter(lambda row: _has_assistant_substring(row, target, str(cap_contains)))
            ds_rest = ds.filter(lambda row: not _has_assistant_substring(row, target, str(cap_contains)))
            ratio = float(cap_ratio)

            if max_samples is not None:
                budget = int(max_samples)
                max_cap = int(budget * ratio)
                take_cap = min(len(ds_cap), max_cap)
                take_rest = min(len(ds_rest), budget - take_cap)
            else:
                take_rest = len(ds_rest)
                max_cap = int(take_rest * ratio / (1.0 - ratio)) if ratio < 1.0 else len(ds_cap)
                take_cap = min(len(ds_cap), max_cap)

            parts = []
            if take_rest > 0:
                parts.append(ds_rest.shuffle(seed=seed).select(range(take_rest)))
            if take_cap > 0:
                parts.append(ds_cap.shuffle(seed=seed).select(range(take_cap)))
            ds = concatenate_datasets(parts).shuffle(seed=seed) if parts else ds.select([])
            print(f"    (cap '{cap_contains}' <= {ratio*100:.0f}%: {take_cap}/{len(ds)} kept)")
        elif max_samples is not None and valid_total > int(max_samples):
            ds = ds.shuffle(seed=seed).select(range(int(max_samples)))

        # 불필요한 여분 컬럼을 정리해 concat 시 스키마 충돌 방지
        keep_cols = {"messages"} if target == "sft" else set(ds.column_names)
        if target == "dpo":
            keep_cols = {"prompt", "chosen", "rejected"}
        elif target == "grpo":
            keep_cols = {"prompt", "ground_truth", "verifier_type"}
        elif target == "cpt":
            keep_cols = {"text"}

        drop_cols = [c for c in ds.column_names if c not in keep_cols]
        if drop_cols:
            ds = ds.remove_columns(drop_cols)

        if keep_source:
            ds = ds.add_column("source", [name] * len(ds))

        counts[name] = len(ds)
        print(f"  - {name:<25s}: {len(ds):>6d} (valid {valid_total} / raw {raw_total})")
        loaded.append(ds)

    if not loaded:
        raise ValueError("No datasets loaded. Check `sources` in config.")

    mixed = concatenate_datasets(loaded).shuffle(seed=seed)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    mixed.to_parquet(str(out_file))

    total_rows = len(mixed)
    print(f"\n=== Summary ({total_rows} rows) ===")
    for name, cnt in counts.items():
        ratio = (cnt / total_rows * 100) if total_rows else 0.0
        warn = "  [WARN: >50% 비중]" if ratio > 50 else ""
        print(f"  - {name:<25s}: {cnt:>6d} ({ratio:5.1f}%){warn}")

    print(f"=== Saved: {out_file} ===")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Gold Parquet datasets into a single mixed Parquet")
    parser.add_argument("--config", default="configs/mix_sft_v1.yaml", help="Mix 설정 YAML 경로")
    parser.add_argument("--base-dir", default=None, help="저장 루트 경로 덮어쓰기 (Colab Drive 경로 등)")
    args = parser.parse_args()

    merge_datasets(config_path=args.config, base_dir_override=args.base_dir)


if __name__ == "__main__":
    main()