# AGENTS.md

Development guidelines for agentic coding agents working on this repository.

## Quick Reference

```bash
# Setup
uv sync                        # production deps only
uv sync --extra dev            # include pytest, ruff, mypy

# Run (requires Supabase credentials — see below)
uv run kozzle-tts generate -a ./voice_ref.wav          # basic
uv run kozzle-tts generate -a ./voice_ref.wav -s 10     # subset
uv run kozzle-tts generate -a ./voice_ref.wav -r 42     # resume from word id

# Experiment tool (L49 Taguchi parameter sweep)
uv run kozzle-tts-tweak -a ./voice_ref.wav
uv run kozzle-tts-tweak -a ./voice_ref.wav -s 2         # 2 words per combo

# Verify (run in this order)
uv run ruff check .            # lint
uv run ruff format --check .   # format check
uv run mypy src/               # typecheck (very permissive config)
uv run pytest                  # tests
uv run pytest tests/test_config.py::test_tts_config_defaults  # single test
```

**Verification order: lint → format → typecheck → test**

## Key Facts

- **Python 3.11 only** (`>=3.11,<3.12` in pyproject.toml)
- **Two CLI entrypoints** defined in `pyproject.toml [project.scripts]`:
  - `kozzle-tts` → `cli.py:app` (main `generate` subcommand)
  - `kozzle-tts-tweak` → `tweak_tts.py:app` (L49 experiment tool)
- **CLI uses `generate` subcommand**: `kozzle-tts generate -a ...`, not `kozzle-tts -a ...`
- **Output is WAV**, not MP3 — files are `{public_id}_word.wav` and `{public_id}_example.wav`
- **`setuptools<70.0.0`** is pinned as a production dependency (needed by torch/chatterbox)
- **Supabase credentials** are read from `~/.config/opencode/opencode.json` under `mcp.supabase.environment` — app fails with `FileNotFoundError` if missing
- **Device auto-detection**: TTS model picks cuda → mps → cpu automatically; can override with `device` param
- **Network retry**: `database.py` retries all Supabase calls (client creation, queries) up to 3 times with exponential backoff on `httpx.TransportError` and `httpx.HTTPStatusError`. Failed retries raise `DatabaseError`. Both `main.py` and `tweak_tts.py` catch `DatabaseError` per-word so a single DB failure doesn't halt the batch.
- **Truncation retry**: `TTSModel._generate_with_retry` retries up to 3 times if audio seems truncated. Attempts 1-2 re-roll with original config; attempt 3 lowers temperature to 0.5. Keeps the best (longest) result across all attempts. `_cleanup_gpu()` clears CUDA or MPS cache once after all attempts.
- **Skip existing files**: `generate_audio(skip_existing=True)` skips generation when the output file already exists (default on). Makes re-runs idempotent.
- **Resilient processing**: word audio failure does not skip its examples — they are processed independently.
- **Profiling logs**: Every run writes a `profile_<timestamp>.jsonl` file in the output directory. Each line is a JSON object with event type (`generation`, `word`, `example`, `summary`), timing, retry counts, and outcomes. Use these files to analyse truncation rates, generation speed, and failure patterns.
- **Logging**: `main.py` and `tweak_tts.py` both configure `logging.basicConfig(level=INFO)` so duration/retry/network messages are visible at runtime
- **mypy is very permissive**: `ignore_missing_imports = true` and many error codes disabled — don't add strictness

## Architecture

```
src/kozzle_tts/
├── __init__.py      # Package version
├── cli.py           # Typer CLI — `app` with `generate` command
├── config.py        # Settings (from opencode.json), TTSConfig, SupabaseConfig
├── database.py      # Supabase client, KorWord/Example dataclasses, retry logic
├── profiling.py     # ProfilingLogger — writes JSONL profiling logs per run
├── tts.py           # TTSModel wrapper around ChatterboxMultilingualTTS
├── tweak_tts.py     # Typer CLI — `app` for L49 Taguchi parameter experiment
└── main.py          # Processor orchestrates DB → TTS → file output
```

Flow: `cli.py` → `main.run()` → `Processor` loads settings from opencode.json, fetches words from Supabase, generates WAV files via TTSModel.

## Exception Hierarchy

```
KozzleTTSError (Exception)    # base in database.py
└── DatabaseError              # includes network retry exhaustion

TTSError (Exception)           # standalone in tts.py, NOT a subclass of KozzleTTSError
```

## Code Style

- Line length: 100
- Double quotes, trailing commas in multi-line
- Use `pathlib.Path` for file paths
- Use `list[T]`, `dict[str, T]` — not `List`, `Dict`
- `dataclass` for data models (KorWord, Example), Pydantic for config (Settings, TTSConfig)
- Ruff rules: `E,F,I,N,W,UP,B,C4,SIM`; `E501` and `B008` ignored

## Database Schema

**kor_word**: id (bigint PK), public_id (uuid), lemma (varchar NOT NULL), definition, pos_id, level, pronunciation, created_at

**example**: id (bigint PK), public_id (uuid), kor_word_id (bigint FK → kor_word.id), text (varchar NOT NULL), type, source, created_at
