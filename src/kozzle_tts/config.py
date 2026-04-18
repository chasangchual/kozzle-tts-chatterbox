"""Configuration management for kozzle-tts."""

import json
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings


class SupabaseConfig(BaseModel):
    """Supabase connection configuration."""

    url: str
    service_role_key: str


class Settings(BaseSettings):
    """Application settings."""

    supabase_url: str | None = None
    supabase_service_role_key: str | None = None
    output_dir: Path = Path("./output")

    @classmethod
    def from_opencode_config(cls) -> "Settings":
        """Load settings from opencode configuration file."""
        config_path = Path.home() / ".config" / "opencode" / "opencode.json"

        if not config_path.exists():
            raise FileNotFoundError(
                f"OpenCode config not found at {config_path}. "
                "Please ensure Supabase credentials are configured."
            )

        with open(config_path) as f:
            config = json.load(f)

        mcp_config = config.get("mcp", {})
        supabase_mcp = mcp_config.get("supabase", {})
        env = supabase_mcp.get("environment", {})

        supabase_url = env.get("SUPABASE_URL")
        supabase_key = env.get("SUPABASE_SERVICE_ROLE_KEY")

        if not supabase_url or not supabase_key:
            raise ValueError(
                "Supabase credentials not found in opencode config. "
                "Ensure SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are set."
            )

        return cls(
            supabase_url=supabase_url,
            supabase_service_role_key=supabase_key,
        )

    def get_supabase_config(self) -> SupabaseConfig:
        """Get Supabase configuration."""
        if not self.supabase_url or not self.supabase_service_role_key:
            raise ValueError("Supabase credentials not configured")
        return SupabaseConfig(
            url=self.supabase_url,
            service_role_key=self.supabase_service_role_key,
        )


class TTSConfig(BaseModel):
    """TTS generation configuration."""

    audio_prompt_path: Path | None = None
    exaggeration: float = 0.5
    temperature: float = 0.8
    cfg_weight: float = 0.5
    repetition_penalty: float = 1.2
    top_p: float = 1.0
    min_p: float = 0.05
    language_id: str = "ko"
