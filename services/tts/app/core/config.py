from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from pydantic import SecretStr, Field

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_env: Literal["development", "production"] = "development"

    tts_device: Literal["cpu", "cuda", "auto"] = "auto"

    tts_model_dir: Path = BASE_DIR / "models" / "mithi"

    api_key: SecretStr = Field(min_length=32)

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
