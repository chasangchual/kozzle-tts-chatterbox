"""Taguchi L49 fractional-factorial TTS parameter experiment.

Generates audio across 49 orthogonal parameter combinations (6 factors × 7
levels) so you can evaluate which exaggeration / temperature / cfg_weight /
repetition_penalty / top_p / min_p settings produce the best Korean TTS
output.

Usage:
    uv run kozzle-tts-tweak -a ./voice_ref.wav
    uv run kozzle-tts-tweak -a ./voice_ref.wav -s 5
    uv run kozzle-tts-tweak -a ./voice_ref.wav --resume-from 10
"""

import csv
import logging
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from kozzle_tts.config import Settings, TTSConfig
from kozzle_tts.database import Database, DatabaseError
from kozzle_tts.profiling import ProfilingLogger
from kozzle_tts.tts import TTSModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

EXAGGERATION_LEVELS = [round(0.2 + 0.1 * i, 1) for i in range(7)]
TEMPERATURE_LEVELS = [round(0.4 + 0.2 * i, 1) for i in range(7)]
CFG_WEIGHT_LEVELS = [round(0.2 + 0.1 * i, 1) for i in range(7)]
REPETITION_PENALTY_LEVELS = [round(0.4 + 0.2 * i, 1) for i in range(7)]
TOP_P_LEVELS = [round(0.2 + 0.1 * i, 1) for i in range(7)]
MIN_P_LEVELS = [round(0.2 + 0.1 * i, 1) for i in range(7)]

PARAM_LEVELS = [
    EXAGGERATION_LEVELS,
    TEMPERATURE_LEVELS,
    CFG_WEIGHT_LEVELS,
    REPETITION_PENALTY_LEVELS,
    TOP_P_LEVELS,
    MIN_P_LEVELS,
]

PARAM_NAMES = [
    "exaggeration",
    "temperature",
    "cfg_weight",
    "repetition_penalty",
    "top_p",
    "min_p",
]

console = Console()
app = typer.Typer(
    name="kozzle-tts-tweak",
    help="Taguchi L49 fractional-factorial TTS parameter experiment",
    add_completion=False,
)


def build_l49_array() -> list[list[int]]:
    """Build an L49(7^6) orthogonal array using GF(7) arithmetic.

    For each pair (i, j) where i, j in {0..6}, column c gets value
    (i + j * (c + 1)) mod 7.  This produces 49 rows x 6 columns where
    every column has each level exactly 7 times and all column pairs are
    orthogonal.
    """
    rows: list[list[int]] = []
    for i in range(7):
        for j in range(7):
            row = [(i + j * (c + 1)) % 7 for c in range(6)]
            rows.append(row)
    return rows


def param_label(name: str, value: float) -> str:
    """Encode a parameter value as a short 2-3 char label for filenames.

    Examples: exaggeration=0.2 -> "e02", temperature=1.6 -> "t16"
    """
    short_names = {
        "exaggeration": "e",
        "temperature": "t",
        "cfg_weight": "c",
        "repetition_penalty": "r",
        "top_p": "p",
        "min_p": "m",
    }
    prefix = short_names[name]
    digits = str(int(round(value * 10))).zfill(2)
    return f"{prefix}{digits}"


def build_combo_filename(params: dict[str, float], public_id: str, suffix: str) -> str:
    """Build a filename like e02_t04_c02_r04_p02_m02_{public_id}_word.wav."""
    parts = [param_label(n, params[n]) for n in PARAM_NAMES]
    return "_".join(parts) + f"_{public_id}_{suffix}.wav"


class ExperimentProcessor:
    """Run L49 TTS parameter experiment."""

    def __init__(
        self,
        settings: Settings,
        audio_prompt_path: Path,
        output_dir: Path,
        subset: int | None = None,
        resume_from: int | None = None,
    ):
        self.settings = settings
        self.audio_prompt_path = audio_prompt_path
        self.output_dir = output_dir
        self.subset = subset
        self.resume_from = resume_from
        self.db = Database(settings.get_supabase_config())
        self.tts = TTSModel()
        self.results: list[dict[str, object]] = []

        # Profiling counters
        self._succeeded_words = 0
        self._failed_words = 0
        self._skipped_words = 0
        self._succeeded_examples = 0
        self._failed_examples = 0
        self._skipped_examples = 0
        self._total_attempts = 0
        self._total_generation_time = 0.0
        self._total_example_count = 0

    def run(self) -> None:
        """Execute the full L49 experiment."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        oa = build_l49_array()

        self._print_experiment_table(oa)

        with ProfilingLogger(self.output_dir) as prof:
            self._prof = prof
            run_start = time.monotonic()

            console.print("[bold blue]Loading TTS model...[/]")
            self.tts.load()
            console.print("[green]Model loaded successfully[/]")

            console.print("[bold blue]Fetching words from database...[/]")
            words = self.db.get_kor_words(subset=self.subset, resume_from=self.resume_from)
            console.print(f"[green]Found {len(words)} words to process[/]")

            if not words:
                console.print("[yellow]No words found to process[/]")
                return

            total_generations = len(oa) * len(words)
            console.print(
                f"[bold]L49 experiment: {len(oa)} combos × {len(words)} words "
                f"= {total_generations} generations[/]"
            )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                combo_task = progress.add_task("[cyan]Combos", total=len(oa))

                for combo_idx, levels in enumerate(oa):
                    params = {PARAM_NAMES[c]: PARAM_LEVELS[c][levels[c]] for c in range(6)}

                    progress.update(
                        combo_task,
                        description=f"[cyan]Combo {combo_idx + 1}/{len(oa)}",
                    )

                    self._run_combo(combo_idx, params, words, progress)
                    progress.update(combo_task, advance=1)

            run_wall = time.monotonic() - run_start

            prof.log_summary(
                total_words=len(oa) * len(words),
                total_examples=self._total_example_count,
                succeeded_words=self._succeeded_words,
                succeeded_examples=self._succeeded_examples,
                failed_words=self._failed_words,
                failed_examples=self._failed_examples,
                skipped_words=self._skipped_words,
                skipped_examples=self._skipped_examples,
                total_wall_time_s=run_wall,
                total_generation_time_s=self._total_generation_time,
                total_attempts=self._total_attempts,
            )

        self._write_results_csv()
        console.print(
            f"[bold green]Experiment complete![/] Results → {self.output_dir / 'experiment_results.csv'}"
        )
        console.print(f"[dim]Profiling log: {prof.path}[/]")

    def _run_combo(
        self,
        combo_idx: int,
        params: dict[str, float],
        words: list,
        progress: Progress,
    ) -> None:
        """Run all words for a single parameter combination."""
        tts_config = TTSConfig(
            audio_prompt_path=self.audio_prompt_path,
            **params,
        )

        suffix = f"combo{combo_idx:03d}"

        for word in words:
            self._generate_word(word, tts_config, params, suffix, progress)

            try:
                examples = self.db.get_examples_for_word(word.id)
            except DatabaseError as e:
                logger.error("Failed to fetch examples for word %s: %s", word.id, e)
                progress.console.print(
                    f"  [red]✗[/] {suffix} failed to fetch examples: {e}",
                )
                continue

            for example in examples:
                self._generate_example(
                    example,
                    tts_config,
                    params,
                    suffix,
                    progress,
                )

    def _generate_word(
        self,
        word,
        config: TTSConfig,
        params: dict[str, float],
        suffix: str,
        progress: Progress,
    ) -> None:
        """Generate audio for a word with experiment params."""
        filename = build_combo_filename(params, str(word.public_id), "word")
        output_path = self.output_dir / filename

        t0 = time.monotonic()
        try:
            result_path = self.tts.generate_audio(word.lemma, output_path, config)
            wall = time.monotonic() - t0
            gen_result = self.tts.last_result

            if gen_result and gen_result.skipped:
                self._skipped_words += 1
                status = "skipped"
                progress.console.print(f"  [dim]⊘[/] {suffix} word: {word.lemma} (skipped)")
            else:
                self._succeeded_words += 1
                status = "succeeded"
                duration = self._get_duration(result_path)
                self.results.append(
                    {
                        "combo_idx": int(suffix.replace("combo", "")),
                        "filename": filename,
                        "word_id": word.id,
                        "lemma": word.lemma,
                        "type": "word",
                        **params,
                        "duration_seconds": round(duration, 3),
                    }
                )
                progress.console.print(f"  [green]✓[/] {suffix} word: {word.lemma}")

            if gen_result:
                self._total_attempts += gen_result.attempts
                self._total_generation_time += gen_result.total_generation_time_s

            self._prof.log_word(
                word_id=word.id,
                public_id=str(word.public_id),
                lemma=word.lemma,
                status=status,
                attempts=gen_result.attempts if gen_result else 0,
                audio_duration_s=gen_result.audio_duration_s if gen_result else None,
                wall_time_s=wall,
            )
        except Exception as e:
            wall = time.monotonic() - t0
            self._failed_words += 1
            logger.error("Failed combo %s word %s: %s", suffix, word.lemma, e)
            progress.console.print(f"  [red]✗[/] {suffix} word: {word.lemma} — {e}")
            self._prof.log_word(
                word_id=word.id,
                public_id=str(word.public_id),
                lemma=word.lemma,
                status="failed",
                attempts=0,
                audio_duration_s=None,
                wall_time_s=wall,
                error=str(e),
            )

    def _generate_example(
        self,
        example,
        config: TTSConfig,
        params: dict[str, float],
        suffix: str,
        progress: Progress,
    ) -> None:
        """Generate audio for an example sentence with experiment params."""
        self._total_example_count += 1
        filename = build_combo_filename(params, str(example.public_id), "example")
        output_path = self.output_dir / filename

        t0 = time.monotonic()
        try:
            result_path = self.tts.generate_audio(example.text, output_path, config)
            wall = time.monotonic() - t0
            gen_result = self.tts.last_result

            if gen_result and gen_result.skipped:
                self._skipped_examples += 1
                status = "skipped"
                progress.console.print(
                    f"  [dim]⊘[/] {suffix} example: {example.text[:30]}... (skipped)"
                )
            else:
                self._succeeded_examples += 1
                status = "succeeded"
                duration = self._get_duration(result_path)
                self.results.append(
                    {
                        "combo_idx": int(suffix.replace("combo", "")),
                        "filename": filename,
                        "word_id": example.kor_word_id,
                        "lemma": example.text[:30],
                        "type": "example",
                        **params,
                        "duration_seconds": round(duration, 3),
                    }
                )
                progress.console.print(f"  [green]✓[/] {suffix} example: {example.text[:30]}...")

            if gen_result:
                self._total_attempts += gen_result.attempts
                self._total_generation_time += gen_result.total_generation_time_s

            self._prof.log_example(
                example_id=example.id,
                public_id=str(example.public_id),
                kor_word_id=example.kor_word_id,
                text=example.text,
                status=status,
                attempts=gen_result.attempts if gen_result else 0,
                audio_duration_s=gen_result.audio_duration_s if gen_result else None,
                wall_time_s=wall,
            )
        except Exception as e:
            wall = time.monotonic() - t0
            self._failed_examples += 1
            logger.error("Failed combo %s example: %s", suffix, str(e))
            progress.console.print(f"  [red]✗[/] {suffix} example — {e}")
            self._prof.log_example(
                example_id=example.id,
                public_id=str(example.public_id),
                kor_word_id=example.kor_word_id,
                text=example.text,
                status="failed",
                attempts=0,
                audio_duration_s=None,
                wall_time_s=wall,
                error=str(e),
            )

    def _get_duration(self, path: Path) -> float:
        """Get duration of a WAV file in seconds."""
        import torchaudio as ta

        info = ta.info(str(path))
        return info.num_frames / info.sample_rate

    def _write_results_csv(self) -> None:
        """Write experiment results to CSV."""
        csv_path = self.output_dir / "experiment_results.csv"
        fieldnames = [
            "combo_idx",
            "filename",
            "word_id",
            "lemma",
            "type",
            *PARAM_NAMES,
            "duration_seconds",
        ]

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.results)

        logger.info("Wrote %d results to %s", len(self.results), csv_path)

    def _print_experiment_table(self, oa: list[list[int]]) -> None:
        """Print a summary table of the L49 design."""
        table = Table(title="L49 Orthogonal Array — Parameter Levels")

        headers = ["Combo"] + [f"{n}\n{PARAM_LEVELS[i]}" for i, n in enumerate(PARAM_NAMES)]
        for h in headers:
            table.add_column(h, justify="center")

        for idx, row in enumerate(oa):
            values = [PARAM_LEVELS[c][row[c]] for c in range(6)]
            table.add_row(str(idx + 1), *[str(v) for v in values])

            if idx >= 9:
                table.add_row("...", *["..." for _ in range(6)])
                break

        if len(oa) > 10:
            table.add_row(f"({len(oa) - 10} more rows)")

        console.print(table)


@app.command()
def run_experiment(
    audio_prompt_path: Path = typer.Option(
        ...,
        "--audio-prompt-path",
        "-a",
        help="Path to the voice reference audio file",
        exists=True,
        readable=True,
    ),
    output_dir: Path = typer.Option(
        Path("./experiment_output"),
        "--output-dir",
        "-o",
        help="Directory for experiment output files",
    ),
    subset: int | None = typer.Option(
        None,
        "--subset",
        "-s",
        help="Maximum number of words to process per combo",
    ),
    resume_from: int | None = typer.Option(
        None,
        "--resume-from",
        "-r",
        help="Resume from word with this id",
    ),
) -> None:
    """Run L49 fractional-factorial TTS parameter experiment."""
    settings = Settings.from_opencode_config()

    processor = ExperimentProcessor(
        settings=settings,
        audio_prompt_path=audio_prompt_path,
        output_dir=output_dir,
        subset=subset,
        resume_from=resume_from,
    )

    processor.run()


if __name__ == "__main__":
    app()
