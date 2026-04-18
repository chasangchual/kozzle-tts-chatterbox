"""Tests for kozzle_tts configuration."""

from pathlib import Path
from unittest.mock import patch

from kozzle_tts.config import Settings, SupabaseConfig, TTSConfig


def test_tts_config_defaults():
    """Test TTSConfig has expected defaults."""
    config = TTSConfig()
    assert config.exaggeration == 0.5
    assert config.temperature == 0.8
    assert config.cfg_weight == 0.5
    assert config.repetition_penalty == 1.2
    assert config.top_p == 1.0
    assert config.min_p == 0.05
    assert config.language_id == "ko"


def test_tts_config_with_audio_prompt():
    """Test TTSConfig with audio prompt path."""
    config = TTSConfig(audio_prompt_path=Path("/tmp/voice.wav"))
    assert config.audio_prompt_path == Path("/tmp/voice.wav")


def test_supabase_config():
    """Test SupabaseConfig model."""
    config = SupabaseConfig(
        url="https://test.supabase.co",
        service_role_key="test-key",
    )
    assert config.url == "https://test.supabase.co"
    assert config.service_role_key == "test-key"


def test_settings_output_dir_default():
    """Test Settings default output directory."""
    settings = Settings(
        supabase_url="https://test.supabase.co",
        supabase_service_role_key="test-key",
    )
    assert settings.output_dir == Path("./output")


@patch("kozzle_tts.config.Path.home")
def test_settings_from_opencode_config(mock_home, tmp_path):
    """Test loading settings from opencode config."""
    config_content = """
    {
        "mcp": {
            "supabase": {
                "environment": {
                    "SUPABASE_URL": "https://test.supabase.co",
                    "SUPABASE_SERVICE_ROLE_KEY": "test-service-key"
                }
            }
        }
    }
    """
    config_dir = tmp_path / ".config" / "opencode"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "opencode.json"
    config_file.write_text(config_content)
    mock_home.return_value = tmp_path

    settings = Settings.from_opencode_config()

    assert settings.supabase_url == "https://test.supabase.co"
    assert settings.supabase_service_role_key == "test-service-key"
