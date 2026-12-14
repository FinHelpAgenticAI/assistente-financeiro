"""Contratos de entrada e saída da API."""

from typing import Annotated, List, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.schemas.models import Architecture, GuardRoute

Mensagem = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
ThreadId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]{8,64}$")]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mensagem: Mensagem
    thread_id: ThreadId = Field(description="Identifica a conversa; gerado pelo cliente.")
    arquitetura: Optional[Architecture] = Field(
        default=None, description="Sem valor, usa a arquitetura padrão (ARQUITETURA_PADRAO)."
    )


class ChatResponse(BaseModel):
    resposta: str
    arquitetura: Architecture
    thread_id: str
    guard_route: Optional[GuardRoute] = None
    intent: Optional[str] = None
    ferramentas: List[str] = []
    verificacoes: Optional[int] = None
    latencia_ms: int


class ArquiteturaInfo(BaseModel):
    id: Architecture
    nome: str
    memoria: bool


class ArquiteturasResponse(BaseModel):
    disponiveis: List[ArquiteturaInfo]
    padrao: Architecture
