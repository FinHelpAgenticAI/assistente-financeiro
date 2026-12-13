"""API web do assistente financeiro.

Um único endpoint de chat atende as três arquiteturas: o campo opcional
"arquitetura" escolhe qual responde e, sem ele, vale ARQUITETURA_PADRAO
(a arquitetura vencedora do benchmark).

Desenvolvimento:  uvicorn src.api.main:app --reload
"""

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.api.schemas import ArquiteturaInfo, ArquiteturasResponse, ChatRequest, ChatResponse
from src.api.service import AssistantService, ConfigurationError
from src.architectures.registry import ARCHITECTURE_LABELS, ARCHITECTURES, MEMORY_ARCHITECTURES
from src.config import AppSettings, get_app_settings

logger = logging.getLogger(__name__)

FRONTEND_DIST: Path = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app(service: Optional[AssistantService] = None, settings: Optional[AppSettings] = None) -> FastAPI:
    settings = settings or get_app_settings()
    service = service or AssistantService()
    limiter = Limiter(key_func=get_remote_address)

    app = FastAPI(title="Assistente financeiro", version="1.0.0")
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/arquiteturas", response_model=ArquiteturasResponse)
    def list_architectures() -> ArquiteturasResponse:
        return ArquiteturasResponse(
            disponiveis=[
                ArquiteturaInfo(id=name, nome=ARCHITECTURE_LABELS[name], memoria=name in MEMORY_ARCHITECTURES)
                for name in ARCHITECTURES
            ],
            padrao=settings.arquitetura_padrao,
        )

    # Síncrono de propósito: o FastAPI roda em threadpool e o invoke dos grafos bloqueia
    @app.post("/api/chat", response_model=ChatResponse)
    @limiter.limit(settings.limite_requisicoes_chat)
    def chat(request: Request, body: ChatRequest) -> ChatResponse:
        architecture = body.arquitetura or settings.arquitetura_padrao
        try:
            turn = service.ask(architecture, body.mensagem, body.thread_id)
        except ConfigurationError as error:
            raise HTTPException(status_code=503, detail=f"Assistente indisponível: {error}") from error
        except Exception as error:
            # Detalhes ficam no log do servidor; o cliente não vê mensagens internas nem dados
            logger.exception("Falha ao responder com a arquitetura %s", architecture)
            raise HTTPException(status_code=502, detail="Não foi possível gerar a resposta agora. Tente novamente.") from error

        return ChatResponse(
            resposta=turn.resposta,
            arquitetura=turn.arquitetura,
            thread_id=body.thread_id,
            guard_route=turn.guard_route,
            intent=turn.intent,
            ferramentas=turn.ferramentas,
            verificacoes=turn.verificacoes,
            latencia_ms=turn.latencia_ms,
        )

    # A interface React (build do Vite) é servida pelo mesmo serviço: um só link no deploy
    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

    return app


app = create_app()
