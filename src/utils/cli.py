"""Funções de apoio à linha de comando (src/app.py)."""

import argparse
from typing import Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from src.architectures.registry import ARCHITECTURES
from src.architectures.workflow import TOOL_INTENTS
from src.schemas.models import NFE
from src.utils.messages import get_tool_results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.app", description="Pergunte ao assistente financeiro sobre as notas fiscais de data/notas_fiscais.json."
    )
    parser.add_argument("pergunta", nargs="?", help="Pergunta ao assistente. Sem ela, abre o modo interativo.")
    parser.add_argument(
        "-a",
        "--arquitetura",
        choices=sorted(ARCHITECTURES),
        default="workflow",
        help="Arquitetura que responde à pergunta (padrão: workflow).",
    )
    parser.add_argument("-d", "--detalhes", action="store_true", help="Mostra a rota do guardrail, a intenção e as ferramentas chamadas.")
    return parser.parse_args(argv)


def tools_called(result: Dict[str, object]) -> List[str]:
    """Ferramentas chamadas na pergunta atual, ou seja, depois da última pergunta do usuário na conversa.

    Uma pergunta barrada no guardrail não entra na conversa: sem esta checagem, ela mostraria as ferramentas da anterior.
    """
    messages = result.get("messages") or []
    if result.get("guard_route") != "in_scope":
        return []
    current_question = max((index for index, message in enumerate(messages) if isinstance(message, HumanMessage)), default=0)
    return [call["name"] for message in messages[current_question:] if isinstance(message, AIMessage) for call in message.tool_calls]


def intents_called(result: Dict[str, object]) -> List[str]:
    """Intenções dos cálculos feitos na pergunta atual, nas três arquiteturas (no multiagente, as ferramentas dos especialistas)."""
    if result.get("guard_route") != "in_scope":
        return []
    intents = [TOOL_INTENTS[item["tool"]] for item in get_tool_results(result.get("messages") or []) if item["tool"] in TOOL_INTENTS]
    return list(dict.fromkeys(intents))


def ask(graph, question: str, transactions: List[NFE], details: bool, config: Optional[Dict[str, object]] = None) -> None:
    result = graph.invoke({"user_query": question, "transactions": transactions}, config)
    print(result.get("assistant_response", ""))
    if details:
        print("\n--- detalhes ---")
        print(f"guardrail: {result.get('guard_route')}")
        if intents_called(result):
            print(f"intenções: {', '.join(intents_called(result))}")
        print(f"verificações: {result.get('verification_attempts', 0)}")
        if result.get("messages"):
            print(f"ferramentas: {', '.join(tools_called(result)) or 'nenhuma'}")


def describe_error(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(str(detail["msg"]).removeprefix("Value error, ") for detail in error.errors())
    return str(error)
