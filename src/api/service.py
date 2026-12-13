"""Ponte entre a API e os grafos das três arquiteturas."""

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.architectures.registry import ARCHITECTURES, MEMORY_ARCHITECTURES
from src.data import load_transactions
from src.schemas.models import NFE, Architecture
from src.utils.cli import describe_error, tools_called


class ConfigurationError(RuntimeError):
    """O grafo não pôde ser montado (ex.: credenciais do provedor ausentes)."""


@dataclass
class TurnResult:
    resposta: str
    arquitetura: Architecture
    guard_route: Optional[str]
    intent: Optional[str]
    ferramentas: List[str] = field(default_factory=list)
    verificacoes: Optional[int] = None
    latencia_ms: int = 0


def messages_this_turn(messages: Sequence[AnyMessage]) -> List[AnyMessage]:
    """Mensagens depois da última pergunta: com memória, o histórico traz turnos anteriores."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return list(messages[index + 1 :])
    return list(messages)


class AssistantService:
    def __init__(
        self,
        builders: Mapping[Architecture, Callable[..., object]] = ARCHITECTURES,
        transactions: Optional[Sequence[NFE]] = None,
    ) -> None:
        self._builders = builders
        self._transactions = list(transactions) if transactions is not None else load_transactions()
        # Um só checkpointer; as threads ficam separadas por arquitetura na chave
        self._checkpointer = InMemorySaver()
        self._graphs: Dict[Architecture, object] = {}
        self._lock = threading.Lock()

    def graph(self, architecture: Architecture):
        """Monta o grafo na primeira vez que é pedido e o reutiliza depois."""
        with self._lock:
            if architecture not in self._graphs:
                builder = self._builders[architecture]
                try:
                    if architecture in MEMORY_ARCHITECTURES:
                        self._graphs[architecture] = builder(checkpointer=self._checkpointer)
                    else:
                        self._graphs[architecture] = builder()
                except ValueError as error:
                    # Credenciais ausentes chegam como ValidationError, subclasse de ValueError
                    raise ConfigurationError(describe_error(error)) from error
            return self._graphs[architecture]

    def ask(self, architecture: Architecture, question: str, thread_id: str) -> TurnResult:
        graph = self.graph(architecture)
        config = None
        if architecture in MEMORY_ARCHITECTURES:
            # Uma conversa fica presa à arquitetura em que começou: os estados são diferentes
            config = {"configurable": {"thread_id": f"{architecture}:{thread_id}"}}

        start = time.perf_counter()
        result: Dict[str, object] = graph.invoke({"user_query": question, "transactions": self._transactions}, config)
        latency_ms = round((time.perf_counter() - start) * 1000)

        guard_route = result.get("guard_route")
        tools: List[str] = []
        intent = result.get("intent")
        if guard_route != "in_scope":
            # Pedido bloqueado: nada rodou neste turno, e o estado guardado é de turnos anteriores
            intent = None
        elif architecture in MEMORY_ARCHITECTURES:
            tools = tools_called({"messages": messages_this_turn(result.get("messages") or [])})
            if not tools:
                intent = None  # a intenção guardada no estado veio de um turno anterior

        return TurnResult(
            resposta=str(result.get("assistant_response", "")),
            arquitetura=architecture,
            guard_route=guard_route,
            intent=intent,
            ferramentas=tools,
            verificacoes=result.get("verification_attempts") if architecture == "workflow" else None,
            latencia_ms=latency_ms,
        )
