"""Registro das três arquiteturas, compartilhado pela CLI e pela API."""

from typing import Callable, Dict, FrozenSet

from src.architectures.multi_agent import build_multi_agent
from src.architectures.single_agent import build_single_agent
from src.architectures.workflow import build_workflow
from src.schemas.models import Architecture

ARCHITECTURES: Dict[Architecture, Callable[..., object]] = {
    "workflow": build_workflow,
    "agente": build_single_agent,
    "multiagente": build_multi_agent,
}

ARCHITECTURE_LABELS: Dict[Architecture, str] = {
    "workflow": "Workflow",
    "agente": "Agente único",
    "multiagente": "Multiagente",
}

# Arquiteturas que aceitam checkpointer e, por isso, lembram a conversa entre turnos
MEMORY_ARCHITECTURES: FrozenSet[Architecture] = frozenset({"agente", "multiagente"})
