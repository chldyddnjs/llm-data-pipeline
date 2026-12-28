from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any, Dict

from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.filters import GopherQualityFilter, LanguageFilter
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import ParquetWriter

class ExactHashDedup(PipelineStep):
    name = "ExactHashDedup"

    def __init__(self):
        super().__init__()
        self._seen: set[str] = set()

    def run(self, data, rank: int = 0, world_size: int = 1):
        for doc in data:
            digest = hashlib.sha256(doc.text.strip().encode("utf-8")).hexdigest()
            if digest in self._seen:
                self.stat_update("dropped_duplicate")
                continue
            self._seen.add(digest)
            self.stat_update("kept")
            yield doc

def run_datatrove_cleaning(bronze_dir: Path, silver_dir: Path, log_dir: Path, cfg: Dict[str, Any]) -> Path:
    silver_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    enable_dedup = bool(cfg.get("enable_exact_dedup", True))
    enable_gopher_filter = bool(cfg.get("enable_gopher_filter", False))

    num_workers = 1 if enable_dedup else int(cfg.get("num_workers", 2))

    pipeline = [
        ParquetReader(str(bronze_dir), text_key="text", glob_pattern="*.parquet"),
        LanguageFilter(
            languages=cfg.get("languages", ["ko", "en"]),
            language_threshold=float(cfg.get("language_threshold", 0.55)),
        ),
        GopherQualityFilter(
            min_doc_words=int(cfg.get("min_doc_words", 5)),
            max_doc_words=int(cfg.get("max_doc_words", 8000)),
        ),
    ]
    if enable_dedup:
        pipeline.append(ExactHashDedup())
    
    if enable_gopher_filter:
        pipeline.append(GopherQualityFilter(
            min_doc_words=int(cfg.get("min_doc_words", 5)),
            max_doc_words=int(cfg.get("max_doc_words", 8000)),
        ))
    
    pipeline.append(ParquetWriter(str(silver_dir), output_filename="${rank}.parquet"))

    LocalPipelineExecutor(pipeline=pipeline, tasks=num_workers, logging_dir=str(log_dir)).run()
    return silver_dir
