"""Core processing logic for kozzle-tts."""

import logging
import time
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from kozzle_tts.config import Settings, TTSConfig
from kozzle_tts.database import Database, DatabaseError, Example, KorWord
from kozzle_tts.profiling import ProfilingLogger
from kozzle_tts.tts import TTSModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

console = Console()


class Processor:
    """Main processor for generating TTS audio."""

    def __init__(
        self,
        settings: Settings,
        tts_config: TTSConfig,
        subset: int | None = None,
        resume_from: int | None = None,
    ):
        self.settings = settings
        self.tts_config = tts_config
        self.subset = subset
        self.resume_from = resume_from
        self.db = Database(settings.get_supabase_config())
        self.tts = TTSModel()

        # Profiling counters
        self._succeeded_words = 0
        self._failed_words = 0
        self._skipped_words = 0
        self._succeeded_examples = 0
        self._failed_examples = 0
        self._skipped_examples = 0
        self._total_attempts = 0
        self._total_generation_time = 0.0

    def process(self) -> None:
        """Process all words and generate TTS audio."""
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)

        with ProfilingLogger(self.settings.output_dir) as prof:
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

            total_examples = 0

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                main_task = progress.add_task(
                    "[cyan]Processing words...",
                    total=len(words),
                )

                for word in words:
                    n_examples = self._process_word(word, progress)
                    total_examples += n_examples
                    progress.update(main_task, advance=1)

            run_wall = time.monotonic() - run_start

            prof.log_summary(
                total_words=len(words),
                total_examples=total_examples,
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

            console.print("[bold green]Processing complete![/]")
            console.print(f"[dim]Profiling log: {prof.path}[/]")

    def _process_word(self, word: KorWord, progress: Progress) -> int:
        """Process a single word and its examples.

        Returns:
            Number of examples processed for this word.
        """
        word_desc = f"[yellow]Word:[/] {word.lemma} (id: {word.id})"
        progress.console.print(word_desc)

        t0 = time.monotonic()
        try:
            self.tts.generate_word_audio(
                lemma=word.lemma,
                public_id=str(word.public_id),
                output_dir=self.settings.output_dir,
                config=self.tts_config,
            )
            wall = time.monotonic() - t0
            result = self.tts.last_result

            if result and result.skipped:
                self._skipped_words += 1
                status = "skipped"
                progress.console.print("  [dim]⊘[/] Skipped existing word audio")
            else:
                self._succeeded_words += 1
                status = "succeeded"
                progress.console.print("  [green]✓[/] Generated word audio")

            if result:
                self._total_attempts += result.attempts
                self._total_generation_time += result.total_generation_time_s
                for att in result.per_attempt:
                    self._prof.log_generation(
                        text=word.lemma,
                        attempt=att["attempt"],
                        max_attempts=result.attempts,
                        duration_s=att["audio_duration_s"],
                        min_expected_s=self.tts._estimate_min_duration(word.lemma),
                        temperature=att["temperature"],
                        generation_time_s=att["generation_time_s"],
                        truncated=att["truncated"],
                    )

            self._prof.log_word(
                word_id=word.id,
                public_id=str(word.public_id),
                lemma=word.lemma,
                status=status,
                attempts=result.attempts if result else 0,
                audio_duration_s=result.audio_duration_s if result else None,
                wall_time_s=wall,
            )
        except Exception as e:
            wall = time.monotonic() - t0
            self._failed_words += 1
            progress.console.print(f"  [red]✗[/] Failed word audio: {e}")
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

        try:
            examples = self.db.get_examples_for_word(word.id)
        except DatabaseError as e:
            progress.console.print(f"  [red]✗[/] Failed to fetch examples: {e}")
            return 0

        if examples:
            progress.console.print(f"  [blue]Found {len(examples)} example(s)[/]")

            for example in examples:
                self._process_example(example, progress)

        return len(examples) if examples else 0

    def _process_example(self, example: Example, progress: Progress) -> None:
        """Process a single example sentence."""
        t0 = time.monotonic()
        try:
            self.tts.generate_example_audio(
                text=example.text,
                public_id=str(example.public_id),
                output_dir=self.settings.output_dir,
                config=self.tts_config,
            )
            wall = time.monotonic() - t0
            result = self.tts.last_result

            if result and result.skipped:
                self._skipped_examples += 1
                status = "skipped"
                progress.console.print(f"    [dim]⊘[/] Skipped existing: {example.text[:30]}...")
            else:
                self._succeeded_examples += 1
                status = "succeeded"
                progress.console.print(f"    [green]✓[/] Generated example: {example.text[:30]}...")

            if result:
                self._total_attempts += result.attempts
                self._total_generation_time += result.total_generation_time_s
                for att in result.per_attempt:
                    self._prof.log_generation(
                        text=example.text,
                        attempt=att["attempt"],
                        max_attempts=result.attempts,
                        duration_s=att["audio_duration_s"],
                        min_expected_s=self.tts._estimate_min_duration(example.text),
                        temperature=att["temperature"],
                        generation_time_s=att["generation_time_s"],
                        truncated=att["truncated"],
                    )

            self._prof.log_example(
                example_id=example.id,
                public_id=str(example.public_id),
                kor_word_id=example.kor_word_id,
                text=example.text,
                status=status,
                attempts=result.attempts if result else 0,
                audio_duration_s=result.audio_duration_s if result else None,
                wall_time_s=wall,
            )
        except Exception as e:
            wall = time.monotonic() - t0
            self._failed_examples += 1
            progress.console.print(f"    [red]✗[/] Failed example: {e}")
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


def run(
    audio_prompt_path: Path,
    output_dir: Path | None = None,
    subset: int | None = None,
    resume_from: int | None = None,
    exaggeration: float = 0.5,
    temperature: float = 0.8,
    cfg_weight: float = 0.5,
    repetition_penalty: float = 1.2,
    top_p: float = 1.0,
    min_p: float = 0.05,
) -> None:
    """Run the TTS generation process.

    Args:
        audio_prompt_path: Path to the voice reference file.
        output_dir: Directory for output files (default: ./output).
        subset: Maximum number of words to process.
        resume_from: Resume from word with this id.
        exaggeration: Emotion intensity (0.0-1.0).
        temperature: Sampling randomness.
        cfg_weight: Classifier-free guidance weight.
        repetition_penalty: Repetition penalty.
        top_p: Nucleus sampling parameter.
        min_p: Minimum probability threshold.
    """
    settings = Settings.from_opencode_config()
    if output_dir:
        settings.output_dir = output_dir

    tts_config = TTSConfig(
        audio_prompt_path=audio_prompt_path,
        exaggeration=exaggeration,
        temperature=temperature,
        cfg_weight=cfg_weight,
        repetition_penalty=repetition_penalty,
        top_p=top_p,
        min_p=min_p,
    )

    processor = Processor(
        settings=settings,
        tts_config=tts_config,
        subset=subset,
        resume_from=resume_from,
    )

    processor.process()
