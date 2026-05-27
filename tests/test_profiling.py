"""Tests for the profiling logger."""

import json

from kozzle_tts.profiling import ProfilingLogger


class TestProfilingLogger:
    """Tests for ProfilingLogger JSONL output."""

    def test_creates_file_in_output_dir(self, tmp_path):
        """Profile log is created inside the given directory."""
        prof = ProfilingLogger(tmp_path)
        assert prof.path.parent == tmp_path
        assert prof.path.name.startswith("profile_")
        assert prof.path.name.endswith(".jsonl")
        prof.close()

    def test_log_generation_writes_jsonl(self, tmp_path):
        """log_generation produces a valid JSON line with expected fields."""
        with ProfilingLogger(tmp_path) as prof:
            prof.log_generation(
                text="안녕하세요",
                attempt=1,
                max_attempts=3,
                duration_s=1.5,
                min_expected_s=0.5,
                temperature=0.8,
                generation_time_s=2.3,
                truncated=False,
            )

        lines = prof.path.read_text().strip().splitlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["event"] == "generation"
        assert data["text"] == "안녕하세요"
        assert data["attempt"] == 1
        assert data["audio_duration_s"] == 1.5
        assert data["generation_time_s"] == 2.3
        assert data["truncated"] is False
        assert "timestamp" in data
        assert "elapsed_s" in data

    def test_log_word_writes_jsonl(self, tmp_path):
        """log_word produces valid JSON with word metadata."""
        with ProfilingLogger(tmp_path) as prof:
            prof.log_word(
                word_id=42,
                public_id="abc-123",
                lemma="사과",
                status="succeeded",
                attempts=1,
                audio_duration_s=0.8,
                wall_time_s=2.5,
            )

        data = json.loads(prof.path.read_text().strip())
        assert data["event"] == "word"
        assert data["word_id"] == 42
        assert data["lemma"] == "사과"
        assert data["status"] == "succeeded"
        assert data["error"] is None

    def test_log_word_with_error(self, tmp_path):
        """log_word records error string for failures."""
        with ProfilingLogger(tmp_path) as prof:
            prof.log_word(
                word_id=1,
                public_id="x",
                lemma="실패",
                status="failed",
                attempts=0,
                audio_duration_s=None,
                wall_time_s=0.1,
                error="model exploded",
            )

        data = json.loads(prof.path.read_text().strip())
        assert data["status"] == "failed"
        assert data["error"] == "model exploded"
        assert data["audio_duration_s"] is None

    def test_log_example_writes_jsonl(self, tmp_path):
        """log_example produces valid JSON with example metadata."""
        with ProfilingLogger(tmp_path) as prof:
            prof.log_example(
                example_id=99,
                public_id="ex-uuid",
                kor_word_id=42,
                text="사과를 먹었습니다",
                status="succeeded",
                attempts=2,
                audio_duration_s=1.2,
                wall_time_s=5.0,
            )

        data = json.loads(prof.path.read_text().strip())
        assert data["event"] == "example"
        assert data["example_id"] == 99
        assert data["text_len"] == 9
        assert data["attempts"] == 2

    def test_log_summary_writes_jsonl(self, tmp_path):
        """log_summary produces valid JSON with aggregate stats."""
        with ProfilingLogger(tmp_path) as prof:
            prof.log_summary(
                total_words=10,
                total_examples=25,
                succeeded_words=8,
                succeeded_examples=20,
                failed_words=1,
                failed_examples=3,
                skipped_words=1,
                skipped_examples=2,
                total_wall_time_s=120.5,
                total_generation_time_s=95.3,
                total_attempts=35,
            )

        data = json.loads(prof.path.read_text().strip())
        assert data["event"] == "summary"
        assert data["total_words"] == 10
        assert data["succeeded_words"] == 8
        assert data["failed_examples"] == 3
        assert data["total_attempts"] == 35

    def test_multiple_events_produce_multiple_lines(self, tmp_path):
        """Each log call appends one line."""
        with ProfilingLogger(tmp_path) as prof:
            prof.log_word(
                word_id=1,
                public_id="a",
                lemma="가",
                status="succeeded",
                attempts=1,
                audio_duration_s=0.5,
                wall_time_s=1.0,
            )
            prof.log_word(
                word_id=2,
                public_id="b",
                lemma="나",
                status="failed",
                attempts=0,
                audio_duration_s=None,
                wall_time_s=0.1,
                error="err",
            )

        lines = prof.path.read_text().strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["word_id"] == 1
        assert json.loads(lines[1])["word_id"] == 2

    def test_context_manager_closes_file(self, tmp_path):
        """File is closed after exiting context manager."""
        prof = ProfilingLogger(tmp_path)
        prof.__enter__()
        prof.__exit__(None, None, None)
        assert prof._file.closed

    def test_elapsed_s_increases(self, tmp_path):
        """elapsed_s field increases between events."""
        with ProfilingLogger(tmp_path) as prof:
            prof.log_word(
                word_id=1,
                public_id="a",
                lemma="가",
                status="succeeded",
                attempts=1,
                audio_duration_s=0.5,
                wall_time_s=1.0,
            )
            prof.log_word(
                word_id=2,
                public_id="b",
                lemma="나",
                status="succeeded",
                attempts=1,
                audio_duration_s=0.5,
                wall_time_s=1.0,
            )

        lines = prof.path.read_text().strip().splitlines()
        e1 = json.loads(lines[0])["elapsed_s"]
        e2 = json.loads(lines[1])["elapsed_s"]
        assert e2 >= e1
