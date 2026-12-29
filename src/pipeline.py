from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
import hashlib
import json
from datasets import load_dataset
from prefect import flow, get_run_logger, task

from src.adapters import get_adapter
from src.datatrove_clean import run_datatrove_cleaning
from src.formatters import build_gold_parquet

@task(retries=2, retry_delay_seconds=10)
def collect_and_normalize(ds_cfg: Dict[str, Any], bronze_dir: Path) -> Path:
    logger = get_run_logger()
    bronze_file = bronze_dir / f"{ds_cfg['name']}.parquet"
    if bronze_file.exists():
        logger.info(f"[SKIP] {bronze_file}")
        return bronze_file

    bronze_dir.mkdir(parents=True, exist_ok=True)
    subset = ds_cfg.get("subset")
    ds = load_dataset(ds_cfg["repo_id"], subset, split=ds_cfg.get("split", "train")) if subset else load_dataset(ds_cfg["repo_id"], split=ds_cfg.get("split", "train"))
    normalized = ds.map(get_adapter(ds_cfg["adapter"]), remove_columns=ds.column_names)
    normalized.to_parquet(str(bronze_file))
    return bronze_file

@task
def clean_dataset(bronze_dir: Path, silver_dir: Path, log_dir: Path, dt_cfg: Dict[str, Any]) -> Path:
    if any(silver_dir.glob("*.parquet")):
        return silver_dir
    return run_datatrove_cleaning(bronze_dir, silver_dir, log_dir, dt_cfg)

@task
def format_dataset(silver_dir: Path, target: str, gold_file: Path) -> Dict[str, Any]:
    return build_gold_parquet(silver_dir, target, gold_file)

@flow(name="llm-data-pipeline")
def run_pipeline(config_path: str, run_id: str, targets: Optional[List[str]] = None, base_dir_override: Optional[str] = None):
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    base_dir = Path(base_dir_override or cfg["storage"]["base_dir"])
    allowed = set(targets) if targets else None

    for ds_cfg in cfg.get("datasets", []):
        if not ds_cfg.get("enabled", True):
            continue
        target = ds_cfg["target"]
        if allowed and target not in allowed:
            continue
        name = ds_cfg["name"]
        
        dt_cfg = cfg.get("datatrove", {})
        dt_hash = hashlib.sha256(
            json.dumps(dt_cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:8]

        bronze_dir = base_dir / "bronze" / run_id / name
        silver_dir = base_dir / "silver" / run_id / f"{name}_{dt_hash}"
        log_dir = base_dir / "logs" / run_id / f"{name}_{dt_hash}"
        gold_file = base_dir / "gold" / target / f"{run_id}_{name}.parquet"

        collect_and_normalize(ds_cfg, bronze_dir)
        clean_dataset(bronze_dir, silver_dir, log_dir, cfg.get("datatrove", {}))
        format_dataset(silver_dir, target, gold_file)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/datasets.yaml")
    p.add_argument("--run-id", default="v1")
    p.add_argument("--targets", nargs="*", choices=["sft", "dpo", "grpo"])
    p.add_argument("--base-dir", default=None)
    a = p.parse_args()
    run_pipeline(a.config, a.run_id, a.targets, a.base_dir)
