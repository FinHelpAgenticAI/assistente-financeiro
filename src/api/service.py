"""Ponte entre a API e os grafos das três arquiteturas."""

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from langgraph.checkpoint.memory import InMemorySaver

from src.architectures.registry import ARCHITECTURES
from src.data import load_transactions
from src.schemas.models import NFE, Architecture, FinancialIntent
from src.utils.cli import describe_error, intents_called, tools_called


class ConfigurationError(RuntimeError):
    """O grafo não pôde ser montado (ex.: credenciais do provedor ausentes)."""


@dataclass
class TurnResult:
    resposta: str
    arquitetura: Architecture
    guard_route: Optional[str]
    intencoes: List[FinancialIntent] = field(default_factory=list)
    ferramentas: List[str] = field(default_factory=list)
    verificacoes: int = 0
    latencia_ms: int = 0


class AssistantService:
    def __init__(
        self,
        builders: Mapping[Architecture, Callable[..., object]] = ARCHITECTURES,
        transactions: Optional[Sequence[NFE]] = None,
    ) -> None:
        self._builders = builders
        self._transactions = list(transactions) if transactions is not None else load_transactions()
        # Um só checkpointer para as três arquiteturas; as threads ficam separadas por arquitetura na chave
        self._checkpointer = InMemorySaver()
        self._graphs: Dict[Architecture, object] = {}
        self._lock = threading.Lock()

    def graph(self, architecture: Architecture):
        """Monta o grafo na primeira vez que é pedido e o reutiliza depois."""
        with self._lock:
            if architecture not in self._graphs:
                try:
                    self._graphs[architecture] = self._builders[architecture](checkpointer=self._checkpointer)
                except ValueError as error:
                    # Credenciais ausentes chegam como ValidationError, subclasse de ValueError
                    raise ConfigurationError(describe_error(error)) from error
            return self._graphs[architecture]

    def ask(self, architecture: Architecture, question: str, thread_id: str) -> TurnResult:
        graph = self.graph(architecture)
        # Uma conversa fica presa à arquitetura em que começou: os estados são diferentes
        config = {"configurable": {"thread_id": f"{architecture}:{thread_id}"}}

        start = time.perf_counter()
        result: Dict[str, object] = graph.invoke({"user_query": question, "transactions": self._transactions}, config)
        latency_ms = round((time.perf_counter() - start) * 1000)

        # O guardrail zera os campos de cada pergunta, e as funções abaixo leem só a pergunta atual
        return TurnResult(
            resposta=str(result.get("assistant_response", "")),
            arquitetura=architecture,
            guard_route=result.get("guard_route"),
            intencoes=intents_called(result),
            ferramentas=tools_called(result),
            verificacoes=result.get("verification_attempts", 0),
            latencia_ms=latency_ms,
        )
