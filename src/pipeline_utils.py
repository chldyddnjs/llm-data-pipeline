from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any


def stable_hash(obj: Any) -> str:
    """설정(dict 등)을 순서와 무관하게 8자리 해시로."""
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:8]


def file_hash(path: str | Path) -> str:
    """파일 내용 해시. 어댑터나 필터 코드가 바뀌면 캐시 키가 바뀌게 한다."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def count_rows(path: str | Path) -> int:
    """parquet 파일 또는 폴더의 총 행 수 (데이터를 읽지 않고 메타데이터만 사용)."""
    import pyarrow.parquet as pq
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.parquet"))
    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)