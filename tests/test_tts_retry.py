"""Tests for TTS retry logic."""

from unittest.mock import MagicMock, patch

import torch

from kozzle_tts.config import TTSConfig
from kozzle_tts.tts import (
    _MAX_TTS_RETRIES,
    _MIN_DURATION_RATE,
    _MIN_DURATION_FLOOR,
    _RETRY_TEMPERATURE,
    GenerationResult,
    TTSModel,
)

# Realistic Korean test sentences — short word, medium phrase, long sentence
_SHORT_WORD = "사과"  # 2 chars, min_duration = floor 0.5s
_MEDIUM_PHRASE = "오늘 날씨가 정말 좋습니다"  # 13 chars, min_duration = 0.845s
_LONG_SENTENCE = (
    "하루종일 현장에서 단조롭게 갇혀있는 생활속에서도 많은 여성분들과 "
    "스몰토크를 하다보니 힘든것도 모르고 내일은 또 어떤 이야기가 전개가 될지 기대가 된다"
)  # 73 chars, min_duration = 4.745s


def _make_wav(duration_seconds: float, sample_rate: int = 24000) -> torch.Tensor:
    """Create a fake wav tensor with the given duration."""
    num_samples = int(duration_seconds * sample_rate)
    return torch.zeros(1, num_samples)


def _make_tts_model(sample_rate: int = 24000) -> TTSModel:
    """Create a TTSModel with a mocked internal model."""
    model = TTSModel(device="cpu")
    model._model = MagicMock()
    model._model.sr = sample_rate
    return model


class TestGenerateWithRetry:
    """Tests for TTSModel._generate_with_retry."""

    def test_short_word_no_retry(self):
        """Short word (사과) succeeds on first attempt when duration >= floor."""
        model = _make_tts_model()
        config = TTSConfig()

        good_wav = _make_wav(0.8)
        model._model.generate.return_value = good_wav

        wav, result = model._generate_with_retry(_SHORT_WORD, config)

        assert model._model.generate.call_count == 1
        assert wav.shape == good_wav.shape
        assert isinstance(result, GenerationResult)
        assert result.attempts == 1
        assert result.audio_duration_s > 0

    def test_medium_phrase_no_retry(self):
        """Medium phrase succeeds immediately with adequate duration."""
        model = _make_tts_model()
        config = TTSConfig()
        min_dur = TTSModel._estimate_min_duration(_MEDIUM_PHRASE)

        good_wav = _make_wav(min_dur + 1.0)
        model._model.generate.return_value = good_wav

        wav, result = model._generate_with_retry(_MEDIUM_PHRASE, config)

        assert model._model.generate.call_count == 1
        assert result.attempts == 1

    def test_long_sentence_retries_on_truncation(self):
        """Long sentence (73 chars) triggers retry when audio is truncated."""
        model = _make_tts_model()
        config = TTSConfig()
        # 73 chars -> min_duration = 73 * 0.065 = 4.745s
        min_dur = TTSModel._estimate_min_duration(_LONG_SENTENCE)
        assert min_dur > 4.0  # sanity check

        truncated_wav = _make_wav(1.5)  # way too short for 73 chars
        good_wav = _make_wav(6.0)
        model._model.generate.side_effect = [truncated_wav, good_wav]

        wav, result = model._generate_with_retry(_LONG_SENTENCE, config)

        assert model._model.generate.call_count == 2
        assert wav.shape == good_wav.shape
        assert result.attempts == 2
        assert result.per_attempt[0]["truncated"] is True
        assert result.per_attempt[1]["truncated"] is False

    def test_long_sentence_keeps_best_across_all_attempts(self):
        """All attempts truncated — returns the longest wav among them."""
        model = _make_tts_model()
        config = TTSConfig()
        # min_duration = 4.745s; all attempts will be below that
        wav_1s = _make_wav(1.0)
        wav_3s = _make_wav(3.0)
        wav_2s = _make_wav(2.0)
        model._model.generate.side_effect = [wav_1s, wav_3s, wav_2s]

        wav, result = model._generate_with_retry(_LONG_SENTENCE, config)

        assert model._model.generate.call_count == _MAX_TTS_RETRIES
        # Should keep the 3s one (longest)
        assert wav.shape == wav_3s.shape
        assert result.attempts == _MAX_TTS_RETRIES
        assert len(result.per_attempt) == _MAX_TTS_RETRIES
        # All were truncated
        assert all(att["truncated"] for att in result.per_attempt)

    def test_long_sentence_third_attempt_lowers_temperature(self):
        """Third attempt on long sentence lowers temperature to _RETRY_TEMPERATURE."""
        model = _make_tts_model()
        config = TTSConfig(temperature=0.8)

        short_wav = _make_wav(0.5)  # always truncated for 73 chars
        model._model.generate.return_value = short_wav

        _wav, result = model._generate_with_retry(_LONG_SENTENCE, config)

        assert model._model.generate.call_count == _MAX_TTS_RETRIES

        # First two calls use original temperature
        call_args_list = model._model.generate.call_args_list
        assert call_args_list[0].kwargs["temperature"] == 0.8
        assert call_args_list[1].kwargs["temperature"] == 0.8
        # Third call uses retry temperature
        assert call_args_list[2].kwargs["temperature"] == _RETRY_TEMPERATURE

        # per_attempt metadata also tracks temperature
        assert result.per_attempt[0]["temperature"] == 0.8
        assert result.per_attempt[2]["temperature"] == _RETRY_TEMPERATURE

    def test_long_sentence_early_exit_on_second_attempt(self):
        """Stops retrying once long sentence meets duration threshold."""
        model = _make_tts_model()
        config = TTSConfig()

        truncated_wav = _make_wav(1.0)
        good_wav = _make_wav(6.0)
        model._model.generate.side_effect = [truncated_wav, good_wav]

        _wav, result = model._generate_with_retry(_LONG_SENTENCE, config)

        # Should stop at 2, not continue to 3
        assert model._model.generate.call_count == 2
        assert result.attempts == 2

    @patch.object(TTSModel, "_cleanup_gpu")
    def test_cleanup_called_once(self, mock_cleanup):
        """GPU cleanup runs exactly once regardless of retry count."""
        model = _make_tts_model()
        config = TTSConfig()

        model._model.generate.return_value = _make_wav(6.0)

        model._generate_with_retry(_LONG_SENTENCE, config)

        mock_cleanup.assert_called_once()

    def test_generation_result_tracks_timing(self):
        """GenerationResult records total generation time for long sentence."""
        model = _make_tts_model()
        config = TTSConfig()

        model._model.generate.return_value = _make_wav(6.0)

        _wav, result = model._generate_with_retry(_LONG_SENTENCE, config)

        assert result.total_generation_time_s >= 0
        assert result.per_attempt[0]["generation_time_s"] >= 0
        assert not result.skipped


class TestEstimateMinDuration:
    """Tests for TTSModel._estimate_min_duration."""

    def test_short_word_gets_floor(self):
        """Short word (사과, 2 chars) gets the floor duration."""
        assert TTSModel._estimate_min_duration(_SHORT_WORD) == _MIN_DURATION_FLOOR

    def test_medium_phrase_uses_character_rate(self):
        """Medium phrase uses per-character rate."""
        expected = len(_MEDIUM_PHRASE) * _MIN_DURATION_RATE
        assert TTSModel._estimate_min_duration(_MEDIUM_PHRASE) == expected

    def test_long_sentence_scales_correctly(self):
        """Long sentence (73 chars) produces a realistic minimum duration."""
        min_dur = TTSModel._estimate_min_duration(_LONG_SENTENCE)
        expected = len(_LONG_SENTENCE) * _MIN_DURATION_RATE
        assert min_dur == expected
        # 73 * 0.065 = 4.745s — sanity check it's in a reasonable range
        assert 4.0 < min_dur < 6.0

    def test_empty_text_gets_floor(self):
        """Empty text gets the floor."""
        assert TTSModel._estimate_min_duration("") == _MIN_DURATION_FLOOR
