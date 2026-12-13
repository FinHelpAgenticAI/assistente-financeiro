from functools import lru_cache
from typing import Literal, Optional

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


LLMProvider = Literal["openai_compatible", "google_genai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = "openai_compatible"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    openai_api_key: Optional[SecretStr] = None
    openai_base_url: Optional[AnyHttpUrl] = None
    openai_model: Optional[str] = None
    google_api_key: Optional[SecretStr] = None
    google_model: Optional[str] = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()