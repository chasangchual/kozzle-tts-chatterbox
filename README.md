# Kozzle TTS

A Korean TTS (Text-to-Speech) command-line application that generates WAV audio files using ChatterBox Multilingual model. It reads Korean vocabulary data from a Supabase database and generates speech for lemmas and example sentences.

## Features

- Korean TTS using ChatterBox Multilingual model
- Zero-shot voice cloning with reference audio
- Automatic truncation detection with retry (lowered temperature)
- GPU memory cleanup between generations
- Progress display with word/lemma information
- Resume capability from specific word ID
- Subset processing for testing
- Configurable TTS parameters (exaggeration, temperature, CFG weight, etc.)
- Taguchi L49 fractional-factorial parameter experiment tool (`kozzle-tts-tweak`)

## Requirements

- Python 3.11
- uv package manager
- Supabase account with `kor_word` and `example` tables

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd kozzle-tts-chatterbox

# Install dependencies with uv
uv sync

# Install with dev dependencies (for development)
uv sync --extra dev
```

## Configuration

The application reads Supabase credentials from `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "supabase": {
      "environment": {
        "SUPABASE_URL": "https://xxx.supabase.co",
        "SUPABASE_SERVICE_ROLE_KEY": "eyJ..."
      }
    }
  }
}
```

## Usage

### Basic Usage

```bash
uv run kozzle-tts generate --audio-prompt-path ./voice_ref.wav
```

### Process a Subset

```bash
# Process only the first 10 words
uv run kozzle-tts generate -a ./voice_ref.wav --subset 10
```

### Resume from Specific Word

```bash
# Resume processing from word ID 42
uv run kozzle-tts generate -a ./voice_ref.wav --resume-from 42
```

### Custom Output Directory

```bash
uv run kozzle-tts generate -a ./voice_ref.wav --output-dir ./my_output
```

### Adjust TTS Parameters

```bash
# Higher emotion intensity, lower temperature for more stable output
uv run kozzle-tts generate -a ./voice_ref.wav --exaggeration 0.7 --temperature 0.7

# Adjust CFG weight for voice cloning fidelity
uv run kozzle-tts generate -a ./voice_ref.wav --cfg-weight 0.3
```

### Parameter Experiments (`kozzle-tts-tweak`)

Run a Taguchi L49 fractional-factorial experiment across all TTS parameters (49 orthogonal combinations of 6 parameters × 7 levels each):

```bash
# Full experiment (49 combos × N words)
uv run kozzle-tts-tweak -a ./voice_ref.wav

# Quick test with 2 words per combo
uv run kozzle-tts-tweak -a ./voice_ref.wav -s 2

# Custom output directory (default: ./experiment_output)
uv run kozzle-tts-tweak -a ./voice_ref.wav -o ./my_exp
```

Output files use hashed filenames encoding all parameters:

```
e02_t04_c02_r04_p02_m02_word.wav
e02_t04_c02_r04_p02_m02_example.wav
```

An `experiment_results.csv` is written with columns: `combo_idx, filename, word_id, lemma, type, exaggeration, temperature, cfg_weight, repetition_penalty, top_p, min_p, duration_seconds`.

Parameter ranges for the experiment:

| Parameter | Levels |
|-----------|--------|
| exaggeration | 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| temperature | 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6 |
| cfg_weight | 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| repetition_penalty | 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6 |
| top_p | 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| min_p | 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |

## CLI Options

| Option | Short | Description | Default |
|--------|-------|-------------|---------|
| `--audio-prompt-path` | `-a` | Path to the voice reference audio file (required) | - |
| `--output-dir` | `-o` | Directory for output files | `./output` |
| `--subset` | `-s` | Maximum number of words to process | All words |
| `--resume-from` | `-r` | Resume from word with this ID | Start from beginning |
| `--exaggeration` | `-e` | Emotion intensity (0.0-1.0) | `0.5` |
| `--temperature` | `-t` | Sampling randomness | `0.8` |
| `--cfg-weight` | `-c` | Classifier-free guidance weight | `0.5` |
| `--repetition-penalty` | `-p` | Repetition penalty | `1.2` |
| `--top-p` | - | Nucleus sampling parameter | `1.0` |
| `--min-p` | - | Minimum probability threshold | `0.05` |

## Database Schema

### kor_word table

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `id` | bigint | NO | Primary key |
| `created_at` | timestamp with time zone | NO | Creation timestamp |
| `public_id` | uuid | NO | Public identifier (used for filename) |
| `lemma` | character varying | NO | Korean word to synthesize |
| `definition` | character varying | YES | Word definition |
| `pos_id` | bigint | YES | Part of speech ID |
| `level` | smallint | YES | Difficulty level |
| `pronunciation` | character varying | YES | Pronunciation guide |

### example table

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `id` | bigint | NO | Primary key |
| `created_at` | timestamp with time zone | NO | Creation timestamp |
| `public_id` | uuid | NO | Public identifier (used for filename) |
| `kor_word_id` | bigint | NO | Foreign key to kor_word.id |
| `text` | character varying | NO | Example sentence to synthesize |
| `type` | character varying | YES | Example type |
| `source` | character varying | YES | Example source |

## Output Files

### `kozzle-tts generate`

Generated audio files are saved to the output directory (default: `./output/`):

- Word audio: `{public_id}_word.wav`
- Example audio: `{public_id}_example.wav`

### `kozzle-tts-tweak`

Experiment audio files are saved to the experiment output directory (default: `./experiment_output/`):

- Parameter-encoded filenames: `e02_t04_c02_r04_p02_m02_word.wav`
- Results CSV: `experiment_results.csv`

## Truncation Handling

The TTS model can produce truncated audio for longer Korean sentences. `TTSModel` automatically:

1. Estimates a minimum duration per character (~0.065s/char, floor 0.5s)
2. If generated audio falls below the estimate, retries once with `temperature=0.5`
3. Calls `torch.cuda.empty_cache()` between generations to prevent VRAM fragmentation

Duration and retry information is logged at `INFO`/`WARNING` level.

## Development

### Run Tests

```bash
uv run pytest
```

### Lint and Format

```bash
uv run ruff check .
uv run ruff format .
```

### Type Check

```bash
uv run mypy src/
```

## TTS Parameter Guide

### Exaggeration (default: 0.5)

Controls emotion intensity. Higher values produce more expressive speech but may reduce stability.

- `0.3-0.5`: Natural, stable speech
- `0.5-0.7`: More expressive, good for dramatic content
- `>0.7`: Very expressive, may become unstable

### Temperature (default: 0.8)

Controls sampling randomness. Lower values produce more deterministic output.

- `0.5-0.7`: More stable, predictable output
- `0.7-1.0`: Natural variation
- `>1.0`: More random, creative output

### CFG Weight (default: 0.5)

Classifier-free guidance weight for voice cloning. Higher values follow the reference voice more closely.

- `0.0`: No guidance, faster but less voice fidelity
- `0.3-0.5`: Good balance of speed and voice quality
- `0.5-0.7`: Strong voice cloning

## License

MIT