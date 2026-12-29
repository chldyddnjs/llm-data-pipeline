from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict

from datatrove.data import Document
from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.filters import GopherQualityFilter, LanguageFilter
from datatrove.pipeline.filters.base_filter import BaseFilter
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.tokens.counter import TokensCounter
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter

HANGUL_RE = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")
HTML_JS_RE = re.compile(r"(<script|<style|<div|<span|javascript:|lorem ipsum)", re.I)
REFUSAL_PHRASES = (
    "죄송하지만 ai 언어모델",
    "ai 언어 모델로서",
    "저는 인공지능",
    "답변드릴 수 없습니다",
    "as an ai language model",
)


class KoreanQualityFilter(BaseFilter):
    """한국어 SFT/QA 데이터용 경량 휴리스틱 품질 필터."""

    name = "KoreanQualityFilter"

    def __init__(
        self,
        min_chars: int = 20,
        max_chars: int = 8000,
        min_hangul_ratio: float = 0.25,
        max_symbol_ratio: float = 0.35,
        exclusion_writer=None,
    ):
        super().__init__(exclusion_writer=exclusion_writer)
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_hangul_ratio = min_hangul_ratio
        self.max_symbol_ratio = max_symbol_ratio

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        text = (doc.text or "").strip()
        n = len(text)
        if n < self.min_chars:
            return False, "too_short"
        if n > self.max_chars:
            return False, "too_long_chars"
        if HTML_JS_RE.search(text):
            return False, "html_js_noise"

        lower = text.lower()
        if any(phrase in lower for phrase in REFUSAL_PHRASES):
            return False, "refusal_boilerplate"

        non_ws = re.sub(r"\s+", "", text)
        denom = max(1, len(non_ws))

        hangul_count = len(HANGUL_RE.findall(non_ws))
        if (hangul_count / denom) < self.min_hangul_ratio:
            return False, "low_hangul_ratio"

        # 한글·영문·숫자를 제외한 기호 비율 체크
        alnum_ko = len(re.findall(r"[가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9]", non_ws))
        symbol_ratio = 1.0 - (alnum_ko / denom)
        if symbol_ratio > self.max_symbol_ratio:
            return False, "high_symbol_ratio"

        return True


class TokenLengthFilter(BaseFilter):
    """TokensCounter가 기록한 metadata['token_count'] 기준 길이 필터."""

    name = "TokenLengthFilter"

    def __init__(self, max_seq_length: int = 1536, exclusion_writer=None):
        super().__init__(exclusion_writer=exclusion_writer)
        self.max_seq_length = max_seq_length

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        tc = doc.metadata.get("token_count")
        if tc is None:
            return True
        if int(tc) > self.max_seq_length:
            return False, "exceeds_max_seq_length"
        return True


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


def run_datatrove_cleaning(
    bronze_dir: Path,
    silver_dir: Path,
    log_dir: Path,
    cfg: Dict[str, Any],
) -> Path:
    silver_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    enable_dedup = bool(cfg.get("enable_exact_dedup", True))
    num_workers = 1 if enable_dedup else int(cfg.get("num_workers", 2))

    dropped_writer = None
    if cfg.get("save_dropped_samples", True):
        dropped_dir = silver_dir.parent / f"{silver_dir.name}_dropped"
        dropped_dir.mkdir(parents=True, exist_ok=True)
        dropped_writer = JsonlWriter(str(dropped_dir), output_filename="${rank}.jsonl.gz")

    pipeline = [
        ParquetReader(str(bronze_dir), text_key="text", glob_pattern="*.parquet"),
        LanguageFilter(
            languages=cfg.get("languages", ["ko", "en"]),
            language_threshold=float(cfg.get("language_threshold", 0.45)),
        ),
    ]

    if cfg.get("enable_korean_filter", True):
        pipeline.append(
            KoreanQualityFilter(
                min_chars=int(cfg.get("min_chars", 20)),
                max_chars=int(cfg.get("max_chars", 8000)),
                min_hangul_ratio=float(cfg.get("min_hangul_ratio", 0.25)),
                max_symbol_ratio=float(cfg.get("max_symbol_ratio", 0.35)),
                exclusion_writer=dropped_writer,
            )
        )

    if cfg.get("enable_gopher_filter", False):
        pipeline.append(
            GopherQualityFilter(
                min_doc_words=int(cfg.get("min_doc_words", 5)),
                max_doc_words=int(cfg.get("max_doc_words", 8000)),
            )
        )

    if cfg.get("enable_tokens_counter", True):
        pipeline.append(
            TokensCounter(
                tokenizer_name_or_path=str(cfg.get("tokenizer_name", "gpt2")),
                count_eos_token=False,
                batch_size=1000,
            )
        )
        max_seq_len = int(cfg.get("max_seq_length", 1536))
        if max_seq_len > 0:
            pipeline.append(
                TokenLengthFilter(
                    max_seq_length=max_seq_len,
                    exclusion_writer=dropped_writer,
                )
            )

    if cfg.get("enable_doc_stats", False):
        from datatrove.pipeline.stats import DocStats

        stats_dir = log_dir / "doc_stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        pipeline.append(DocStats(output_folder=str(stats_dir)))

    if enable_dedup:
        pipeline.append(ExactHashDedup())

    pipeline.append(ParquetWriter(str(silver_dir), output_filename="${rank}.parquet"))

    LocalPipelineExecutor(pipeline=pipeline, tasks=num_workers, logging_dir=str(log_dir)).run()
    return silver_dir