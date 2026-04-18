"""CLI entry point for kozzle-tts."""

from pathlib import Path

import typer
from rich.console import Console

from kozzle_tts import __version__
from kozzle_tts.main import run

app = typer.Typer(
    name="kozzle-tts",
    help="Korean TTS generator using ChatterBox",
    add_completion=False,
)
console = Console()


def version_callback(value: bool) -> None:
    """Show version and exit."""
    if value:
        console.print(f"kozzle-tts version: {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show version and exit",
        callback=version_callback,
        is_eager=True,
    ),
) -> None:
    """Korean TTS generator using ChatterBox."""
    pass


@app.command()
def generate(
    audio_prompt_path: Path = typer.Option(
        ...,
        "--audio-prompt-path",
        "-a",
        help="Path to the voice reference audio file",
        exists=True,
        readable=True,
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Directory for output files (default: ./output)",
    ),
    subset: int | None = typer.Option(
        None,
        "--subset",
        "-s",
        help="Maximum number of words to process",
    ),
    resume_from: int | None = typer.Option(
        None,
        "--resume-from",
        "-r",
        help="Resume from word with this id",
    ),
    exaggeration: float = typer.Option(
        0.5,
        "--exaggeration",
        "-e",
        help="Emotion intensity (0.0-1.0)",
        min=0.0,
        max=1.0,
    ),
    temperature: float = typer.Option(
        0.8,
        "--temperature",
        "-t",
        help="Sampling randomness",
        min=0.1,
        max=2.0,
    ),
    cfg_weight: float = typer.Option(
        0.5,
        "--cfg-weight",
        "-c",
        help="Classifier-free guidance weight",
        min=0.0,
        max=1.0,
    ),
    repetition_penalty: float = typer.Option(
        1.2,
        "--repetition-penalty",
        "-p",
        help="Repetition penalty",
        min=1.0,
        max=2.0,
    ),
    top_p: float = typer.Option(
        1.0,
        "--top-p",
        help="Nucleus sampling parameter",
        min=0.1,
        max=1.0,
    ),
    min_p: float = typer.Option(
        0.05,
        "--min-p",
        help="Minimum probability threshold",
        min=0.0,
        max=1.0,
    ),
) -> None:
    """Generate Korean TTS audio files."""
    try:
        run(
            audio_prompt_path=audio_prompt_path,
            output_dir=output_dir,
            subset=subset,
            resume_from=resume_from,
            exaggeration=exaggeration,
            temperature=temperature,
            cfg_weight=cfg_weight,
            repetition_penalty=repetition_penalty,
            top_p=top_p,
            min_p=min_p,
        )
    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/]")
        raise typer.Exit(1) from None
    except ValueError as e:
        console.print(f"[red]Error: {e}[/]")
        raise typer.Exit(1) from None
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/]")
        raise typer.Exit(1) from None


if __name__ == "__main__":
    app()
