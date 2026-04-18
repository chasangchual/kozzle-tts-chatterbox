"""Core processing logic for kozzle-tts."""

import logging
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
from kozzle_tts.database import Database, Example, KorWord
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

    def process(self) -> None:
        """Process all words and generate TTS audio."""
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)

        console.print("[bold blue]Loading TTS model...[/]")
        self.tts.load()
        console.print("[green]Model loaded successfully[/]")

        console.print("[bold blue]Fetching words from database...[/]")
        words = self.db.get_kor_words(subset=self.subset, resume_from=self.resume_from)
        console.print(f"[green]Found {len(words)} words to process[/]")

        if not words:
            console.print("[yellow]No words found to process[/]")
            return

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
                self._process_word(word, progress)
                progress.update(main_task, advance=1)

        console.print("[bold green]Processing complete![/]")

    def _process_word(self, word: KorWord, progress: Progress) -> None:
        """Process a single word and its examples."""
        word_desc = f"[yellow]Word:[/] {word.lemma} (id: {word.id})"
        progress.console.print(word_desc)

        try:
            self.tts.generate_word_audio(
                lemma=word.lemma,
                public_id=str(word.public_id),
                output_dir=self.settings.output_dir,
                config=self.tts_config,
            )
            progress.console.print("  [green]✓[/] Generated word audio")
        except Exception as e:
            progress.console.print(f"  [red]✗[/] Failed word: {e}")
            return

        examples = self.db.get_examples_for_word(word.id)
        if examples:
            progress.console.print(f"  [blue]Found {len(examples)} example(s)[/]")

            for example in examples:
                self._process_example(example, progress)

    def _process_example(self, example: Example, progress: Progress) -> None:
        """Process a single example sentence."""
        try:
            self.tts.generate_example_audio(
                text=example.text,
                public_id=str(example.public_id),
                output_dir=self.settings.output_dir,
                config=self.tts_config,
            )
            progress.console.print(f"    [green]✓[/] Generated example: {example.text[:30]}...")
        except Exception as e:
            progress.console.print(f"    [red]✗[/] Failed example: {e}")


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
