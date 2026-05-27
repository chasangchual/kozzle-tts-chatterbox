"""ChatterBox TTS wrapper."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torchaudio as ta

from kozzle_tts.config import TTSConfig

logger = logging.getLogger(__name__)

_MIN_DURATION_RATE = 0.065
_MIN_DURATION_FLOOR = 0.5
_MAX_TTS_RETRIES = 3
_RETRY_TEMPERATURE = 0.5


class TTSError(Exception):
    """TTS-related error."""

    pass


@dataclass
class GenerationResult:
    """Result metadata from a single generate_audio call."""

    attempts: int = 0
    audio_duration_s: float = 0.0
    total_generation_time_s: float = 0.0
    skipped: bool = False
    per_attempt: list[dict] = field(default_factory=list)


class TTSModel:
    """Wrapper for ChatterBox Multilingual TTS model."""

    def __init__(self, device: str = "auto"):
        """Initialize the TTS model.

        Args:
            device: Device to use ("cuda", "mps", "cpu", or "auto").
        """
        self._model = None
        self._device = device
        self._config: TTSConfig | None = None
        self.last_result: GenerationResult | None = None

    def _get_device(self) -> str:
        """Determine the best available device."""
        if self._device != "auto":
            return self._device

        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _estimate_min_duration(text: str) -> float:
        """Estimate minimum expected audio duration for given text.

        Uses a conservative per-character rate for Korean. Returns a
        minimum floor so single characters don't produce near-zero thresholds.
        """
        return max(len(text) * _MIN_DURATION_RATE, _MIN_DURATION_FLOOR)

    def load(self) -> None:
        """Load the ChatterBox Multilingual model."""
        from chatterbox import ChatterboxMultilingualTTS

        device = self._get_device()
        self._model = ChatterboxMultilingualTTS.from_pretrained(device=device)

    @property
    def model(self):
        """Get the loaded model."""
        if self._model is None:
            self.load()
        return self._model

    @property
    def sample_rate(self) -> int:
        """Get the model's sample rate."""
        return self.model.sr

    def generate_audio(
        self,
        text: str,
        output_path: Path,
        config: TTSConfig,
        skip_existing: bool = True,
    ) -> Path:
        """Generate audio for text and save to file.

        After this call, ``self.last_result`` holds a :class:`GenerationResult`
        with timing and retry metadata for the most recent generation.

        Args:
            text: Text to synthesize.
            output_path: Path to save the audio file.
            config: TTS configuration.
            skip_existing: If True, skip generation when output file already exists.

        Returns:
            Path to the saved audio file.
        """
        if skip_existing and output_path.exists():
            logger.info("Skipping existing file: %s", output_path)
            self.last_result = GenerationResult(skipped=True)
            return output_path

        if self._model is None:
            self.load()

        wav, result = self._generate_with_retry(text, config)
        self.last_result = result

        output_path.parent.mkdir(parents=True, exist_ok=True)
        ta.save(str(output_path), wav, self.sample_rate)

        return output_path

    def _generate_with_retry(self, text: str, config: TTSConfig) -> tuple[object, GenerationResult]:
        """Generate audio, retrying up to _MAX_TTS_RETRIES times if truncated.

        Strategy:
          - Attempt 1: original config
          - Attempt 2: re-roll with same config (model is non-deterministic)
          - Attempt 3+: lower temperature to _RETRY_TEMPERATURE

        Keeps the best (longest duration) result across all attempts.

        Returns:
            (wav_tensor, GenerationResult) — the best wav and profiling metadata.
        """
        min_duration = self._estimate_min_duration(text)
        best_wav = None
        best_duration = 0.0
        result = GenerationResult()

        for attempt in range(1, _MAX_TTS_RETRIES + 1):
            if attempt <= 2:
                attempt_config = config
            else:
                attempt_config = config.model_copy(
                    update={"temperature": _RETRY_TEMPERATURE},
                )

            t0 = time.monotonic()
            wav = self._generate(text, attempt_config)
            gen_time = time.monotonic() - t0

            duration = wav.shape[-1] / self.sample_rate
            truncated = duration < min_duration

            result.per_attempt.append(
                {
                    "attempt": attempt,
                    "audio_duration_s": round(duration, 3),
                    "generation_time_s": round(gen_time, 3),
                    "temperature": attempt_config.temperature,
                    "truncated": truncated,
                }
            )
            result.total_generation_time_s += gen_time

            logger.info(
                "TTS attempt %d/%d: text=%r (%d chars), duration=%.2fs, "
                "min_expected=%.2fs, temp=%.2f, gen_time=%.2fs",
                attempt,
                _MAX_TTS_RETRIES,
                text[:50],
                len(text),
                duration,
                min_duration,
                attempt_config.temperature,
                gen_time,
            )

            if duration > best_duration:
                best_wav = wav
                best_duration = duration

            if best_duration >= min_duration:
                break

            if attempt < _MAX_TTS_RETRIES:
                logger.warning(
                    "Audio may be truncated (%.2fs < %.2fs). Retrying (%d/%d)...",
                    best_duration,
                    min_duration,
                    attempt + 1,
                    _MAX_TTS_RETRIES,
                )

        if best_duration < min_duration:
            logger.warning(
                "All %d attempts produced short audio for %r: best=%.2fs, expected>=%.2fs",
                _MAX_TTS_RETRIES,
                text[:50],
                best_duration,
                min_duration,
            )

        result.attempts = len(result.per_attempt)
        result.audio_duration_s = best_duration
        result.total_generation_time_s = round(result.total_generation_time_s, 3)

        self._cleanup_gpu()
        return best_wav, result

    def _generate(self, text: str, config: TTSConfig):
        """Call the model's generate method with the given config."""
        kwargs = {
            "text": text,
            "language_id": config.language_id,
            "exaggeration": config.exaggeration,
            "temperature": config.temperature,
            "cfg_weight": config.cfg_weight,
            "repetition_penalty": config.repetition_penalty,
            "top_p": config.top_p,
            "min_p": config.min_p,
        }

        if config.audio_prompt_path:
            kwargs["audio_prompt_path"] = str(config.audio_prompt_path)

        return self._model.generate(**kwargs)

    @staticmethod
    def _cleanup_gpu() -> None:
        """Release unused GPU memory between generations."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def generate_word_audio(
        self,
        lemma: str,
        public_id: str,
        output_dir: Path,
        config: TTSConfig,
    ) -> Path:
        """Generate audio for a Korean word.

        Args:
            lemma: The word to synthesize.
            public_id: UUID string for filename.
            output_dir: Directory to save the file.
            config: TTS configuration.

        Returns:
            Path to the saved audio file.
        """
        output_path = output_dir / f"{public_id}_word.wav"
        return self.generate_audio(lemma, output_path, config)

    def generate_example_audio(
        self,
        text: str,
        public_id: str,
        output_dir: Path,
        config: TTSConfig,
    ) -> Path:
        """Generate audio for an example sentence.

        Args:
            text: The sentence to synthesize.
            public_id: UUID string for filename.
            output_dir: Directory to save the file.
            config: TTS configuration.

        Returns:
            Path to the saved audio file.
        """
        output_path = output_dir / f"{public_id}_example.wav"
        return self.generate_audio(text, output_path, config)
