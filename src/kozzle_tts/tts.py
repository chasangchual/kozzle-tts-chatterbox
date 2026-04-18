"""ChatterBox TTS wrapper."""

import logging
from pathlib import Path

import torch
import torchaudio as ta

from kozzle_tts.config import TTSConfig

logger = logging.getLogger(__name__)

_MIN_DURATION_RATE = 0.065
_RETRY_TEMPERATURE = 0.5
_MIN_DURATION_FLOOR = 0.5


class TTSError(Exception):
    """TTS-related error."""

    pass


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
    ) -> Path:
        """Generate audio for text and save to file.

        Args:
            text: Text to synthesize.
            output_path: Path to save the audio file.
            config: TTS configuration.

        Returns:
            Path to the saved audio file.
        """
        if self._model is None:
            self.load()

        wav = self._generate_with_retry(text, config)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        ta.save(str(output_path), wav, self.sample_rate)

        return output_path

    def _generate_with_retry(self, text: str, config: TTSConfig):
        """Generate audio, retrying with lower temperature if output seems truncated."""
        wav = self._generate(text, config)
        duration = wav.shape[-1] / self.sample_rate
        min_duration = self._estimate_min_duration(text)

        logger.info(
            "Generated audio: text=%r (%d chars), duration=%.2fs, min_expected=%.2fs",
            text[:50],
            len(text),
            duration,
            min_duration,
        )

        if duration < min_duration:
            logger.warning(
                "Audio may be truncated: got %.2fs for %d chars (expected >= %.2fs). "
                "Retrying with temperature=%.1f",
                duration,
                len(text),
                min_duration,
                _RETRY_TEMPERATURE,
            )
            retry_config = config.model_copy(update={"temperature": _RETRY_TEMPERATURE})
            wav = self._generate(text, retry_config)
            retry_duration = wav.shape[-1] / self.sample_rate

            logger.info(
                "Retry result: duration=%.2fs (previous=%.2fs, expected>=%.2fs)",
                retry_duration,
                duration,
                min_duration,
            )

            if retry_duration <= duration:
                logger.warning(
                    "Retry did not improve duration (%.2fs <= %.2fs), keeping retry result anyway",
                    retry_duration,
                    duration,
                )

        self._cleanup_gpu()
        return wav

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
