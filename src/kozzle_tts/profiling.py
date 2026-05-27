"""Profiling log writer for TTS generation runs.

Writes structured JSONL (one JSON object per line) to a timestamped file
in the output directory.  Each event records timing, retry counts, durations,
and outcomes so you can later analyse bottlenecks and failure patterns.

Usage:
    prof = ProfilingLogger(output_dir)   # creates <output_dir>/profile_<ts>.jsonl
    prof.log_generation(...)             # per-generate-call event
    prof.log_word(...)                   # per-word summary
    prof.log_example(...)               # per-example summary
    prof.log_summary(...)               # end-of-run totals
    prof.close()                        # flush & close file
"""

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ProfilingLogger:
    """Append-only JSONL profiling log writer."""

    def __init__(self, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
        self._path = output_dir / f"profile_{ts}.jsonl"
        self._file = open(self._path, "a")  # noqa: SIM115
        self._start_time = time.monotonic()
        logger.info("Profiling log: %s", self._path)

    @property
    def path(self) -> Path:
        """Return the path to the profiling log file."""
        return self._path

    def _write(self, event: dict[str, Any]) -> None:
        """Write a single JSON line with a wall-clock timestamp."""
        event["timestamp"] = datetime.now(tz=UTC).isoformat()
        event["elapsed_s"] = round(time.monotonic() - self._start_time, 3)
        self._file.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._file.flush()

    def log_generation(
        self,
        *,
        text: str,
        attempt: int,
        max_attempts: int,
        duration_s: float,
        min_expected_s: float,
        temperature: float,
        generation_time_s: float,
        truncated: bool,
    ) -> None:
        """Log a single model.generate() call."""
        self._write(
            {
                "event": "generation",
                "text": text[:80],
                "text_len": len(text),
                "attempt": attempt,
                "max_attempts": max_attempts,
                "audio_duration_s": round(duration_s, 3),
                "min_expected_s": round(min_expected_s, 3),
                "temperature": temperature,
                "generation_time_s": round(generation_time_s, 3),
                "truncated": truncated,
            }
        )

    def log_word(
        self,
        *,
        word_id: int,
        public_id: str,
        lemma: str,
        status: str,
        attempts: int,
        audio_duration_s: float | None,
        wall_time_s: float,
        error: str | None = None,
    ) -> None:
        """Log the outcome of processing a single word."""
        self._write(
            {
                "event": "word",
                "word_id": word_id,
                "public_id": public_id,
                "lemma": lemma,
                "status": status,
                "attempts": attempts,
                "audio_duration_s": round(audio_duration_s, 3)
                if audio_duration_s is not None
                else None,
                "wall_time_s": round(wall_time_s, 3),
                "error": error,
            }
        )

    def log_example(
        self,
        *,
        example_id: int,
        public_id: str,
        kor_word_id: int,
        text: str,
        status: str,
        attempts: int,
        audio_duration_s: float | None,
        wall_time_s: float,
        error: str | None = None,
    ) -> None:
        """Log the outcome of processing a single example."""
        self._write(
            {
                "event": "example",
                "example_id": example_id,
                "public_id": public_id,
                "kor_word_id": kor_word_id,
                "text": text[:80],
                "text_len": len(text),
                "status": status,
                "attempts": attempts,
                "audio_duration_s": round(audio_duration_s, 3)
                if audio_duration_s is not None
                else None,
                "wall_time_s": round(wall_time_s, 3),
                "error": error,
            }
        )

    def log_summary(
        self,
        *,
        total_words: int,
        total_examples: int,
        succeeded_words: int,
        succeeded_examples: int,
        failed_words: int,
        failed_examples: int,
        skipped_words: int,
        skipped_examples: int,
        total_wall_time_s: float,
        total_generation_time_s: float,
        total_attempts: int,
    ) -> None:
        """Log end-of-run summary statistics."""
        self._write(
            {
                "event": "summary",
                "total_words": total_words,
                "total_examples": total_examples,
                "succeeded_words": succeeded_words,
                "succeeded_examples": succeeded_examples,
                "failed_words": failed_words,
                "failed_examples": failed_examples,
                "skipped_words": skipped_words,
                "skipped_examples": skipped_examples,
                "total_wall_time_s": round(total_wall_time_s, 3),
                "total_generation_time_s": round(total_generation_time_s, 3),
                "total_attempts": total_attempts,
            }
        )

    def close(self) -> None:
        """Flush and close the log file."""
        if not self._file.closed:
            self._file.close()
            logger.info("Profiling log closed: %s", self._path)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
