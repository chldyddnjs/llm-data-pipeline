from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from datasets import load_dataset
from prefect import flow, get_run_logger, task

import src.adapters as adapters_mod
import src.datatrove_clean as dtc_mod
from src.adapters import get_adapter
from src.datatrove_clean import run_datatrove_cleaning
from src.formatters import build_gold_parquet
from src.pipeline_utils import count_rows, file_hash, stable_hash


@task(retries=2, retry_delay_seconds=10)
def collect_and_normalize(ds_cfg: Dict[str, Any], bronze_dir: Path) -> Path:
    logger = get_run_logger()
    bronze_file = bronze_dir / f"{ds_cfg['name']}.parquet"
    if bronze_file.exists():
        logger.info(f"[SKIP] {bronze_file}")
        return bronze_file

    bronze_dir.mkdir(parents=True, exist_ok=True)
    args = (ds_cfg["repo_id"], ds_cfg["subset"]) if ds_cfg.get("subset") else (ds_cfg["repo_id"],)
    ds = load_dataset(*args, split=ds_cfg.get("split", "train"))
    loaded = len(ds)
    n = ds_cfg.get("sample_n")
    if n:   # 앞에서 자르지 않고 시드 고정 무작위 추출
        ds = ds.shuffle(seed=int(ds_cfg.get("sample_seed", 42))).select(range(min(int(n), len(ds))))
    normalized = ds.map(get_adapter(ds_cfg["adapter"]), remove_columns=ds.column_names)
    normalized.to_parquet(str(bronze_file))
    (bronze_dir / "_meta.json").write_text(
        json.dumps({"loaded": loaded, "sampled": len(ds), "bronze_rows": len(normalized)}), encoding="utf-8")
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
    logger = get_run_logger()
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    base_dir = Path(base_dir_override or cfg["storage"]["base_dir"])
    allowed = set(targets) if targets else None
    dt_cfg = cfg.get("datatrove", {})

    # 어댑터·필터 코드가 바뀌면 캐시 키가 바뀌어 이전 결과를 재사용하지 않는다
    adapters_hash = file_hash(adapters_mod.__file__)
    dt_hash = stable_hash({"cfg": dt_cfg, "code": file_hash(dtc_mod.__file__)})

    for ds_cfg in cfg.get("datasets", []):
        if not ds_cfg.get("enabled", True):
            continue
        target = ds_cfg["target"]
        if allowed and target not in allowed:
            continue
        name = ds_cfg["name"]

        b_key = stable_hash({**{k: ds_cfg.get(k) for k in ("repo_id", "subset", "split", "adapter", "sample_n", "sample_seed")},
                             "adapters": adapters_hash})
        # 폴더 이름에 키를 넣어, 예전 버전 파일이 같은 폴더에 섞여 읽히는 일을 막는다
        bronze_dir = base_dir / "bronze" / run_id / f"{name}_{b_key}"
        silver_dir = base_dir / "silver" / run_id / f"{name}_{b_key}_{dt_hash}"
        log_dir = base_dir / "logs" / run_id / f"{name}_{b_key}_{dt_hash}"
        gold_file = base_dir / "gold" / target / f"{run_id}_{name}.parquet"

        collect_and_normalize(ds_cfg, bronze_dir)
        clean_dataset(bronze_dir, silver_dir, log_dir, dt_cfg)
        gold = format_dataset(silver_dir, target, gold_file)

        meta_path = bronze_dir / "_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        report = {"name": name, "run_id": run_id, "bronze_key": b_key, "datatrove_key": dt_hash,
                  **meta, "silver_rows": count_rows(silver_dir) if any(silver_dir.glob("*.parquet")) else 0, "gold": gold}
        rep_dir = base_dir / "reports" / run_id
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"[{name}] 불러옴 {meta.get('loaded')} → 표본 {meta.get('sampled')} → bronze {meta.get('bronze_rows')} "
                    f"→ silver {report['silver_rows']} → gold {gold['output_rows']} (invalid {gold['invalid_rows']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/datasets.yaml")
    p.add_argument("--run-id", default="v1")
    p.add_argument("--targets", nargs="*", choices=["sft", "dpo", "grpo"])
    p.add_argument("--base-dir", default=None)
    a = p.parse_args()
    run_pipeline(a.config, a.run_id, a.targets, a.base_dir)