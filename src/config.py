from functools import lru_cache
from typing import Dict, Literal, Optional, Tuple

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.schemas.models import Architecture

LLMProvider = Literal["openai_compatible", "google_genai"]

# Credenciais exigidas por provedor
REQUIRED_CREDENTIALS: Dict[LLMProvider, Tuple[str, ...]] = {
    "openai_compatible": ("openai_api_key", "openai_base_url", "openai_model"),
    "google_genai": ("google_api_key", "google_model"),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: LLMProvider = "openai_compatible"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    openai_api_key: Optional[SecretStr] = None
    openai_base_url: Optional[AnyHttpUrl] = None
    openai_model: Optional[str] = None
    google_api_key: Optional[SecretStr] = None
    google_model: Optional[str] = None

    @model_validator(mode="after")
    def require_provider_credentials(self) -> "Settings":
        missing = [name.upper() for name in REQUIRED_CREDENTIALS[self.llm_provider] if not getattr(self, name)]
        if missing:
            raise ValueError(f"O provedor {self.llm_provider} exige {', '.join(missing)}.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class AppSettings(BaseSettings):
    """Configuração da aplicação web, separada das credenciais do modelo.

    Fica fora de Settings para que a API suba e informe a arquitetura padrão
    mesmo quando faltam credenciais (o erro aparece só na hora de responder).
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Arquitetura usada quando a requisição não escolhe uma: deve ser a vencedora do benchmark
    arquitetura_padrao: Architecture = "workflow"
    # Limite de requisições de chat por IP (sintaxe do slowapi), já que cada uma gasta tokens
    limite_requisicoes_chat: str = "20/minute"


@lru_cache(maxsize=1)
def get_app_settings() -> AppSettings:
    return AppSettings()
