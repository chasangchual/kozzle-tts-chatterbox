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

# Verify
uv run ruff check .            # lint
uv run ruff format .           # format
uv run mypy src/               # typecheck (very permissive config)
uv run pytest                  # tests (only test_config.py exists currently)
uv run pytest tests/test_config.py::test_tts_config_defaults  # single test
```

**Verification order: lint → typecheck → test**

## Key Facts

- **Python 3.11 only** (`>=3.11,<3.12` in pyproject.toml)
- **CLI uses `generate` subcommand**: `kozzle-tts generate -a ...`, not `kozzle-tts -a ...`
- **Output is WAV**, not MP3 — files are `{public_id}_word.wav` and `{public_id}_example.wav`
- **`setuptools<70.0.0`** is pinned as a production dependency (needed by torch/chatterbox)
- **Supabase credentials** are read from `~/.config/opencode/opencode.json` under `mcp.supabase.environment` — app fails with `FileNotFoundError` if missing
- **Device auto-detection**: TTS model picks cuda → mps → cpu automatically; can override with `device` param
- **Truncation handling**: `TTSModel` validates audio duration per character (`_estimate_min_duration`). If output seems truncated, it retries once with `temperature=0.5`. `torch.cuda.empty_cache()` is called after each generation on CUDA.
- **Logging**: `main.py` configures `logging.basicConfig(level=INFO)` so duration/retry messages from `tts.py` are visible at runtime
- **mypy is very permissive**: `ignore_missing_imports = true` and many error codes disabled — don't add strictness

## Architecture

```
src/kozzle_tts/
├── cli.py           # Typer CLI — `app` with `generate` command
├── config.py        # Settings (from opencode.json), TTSConfig, SupabaseConfig
├── database.py      # Supabase client, KorWord/Example dataclasses
├── tts.py           # TTSModel wrapper around ChatterboxMultilingualTTS
└── main.py          # Processor orchestrates DB → TTS → file output
```

Flow: `cli.py` → `main.run()` → `Processor` loads settings from opencode.json, fetches words from Supabase, generates WAV files via TTSModel.

## Exception Hierarchy

```
KozzleTTSError (Exception)    # base in database.py
└── DatabaseError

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