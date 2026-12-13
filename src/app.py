"""Linha de comando do assistente financeiro.

Uso:
    python -m src.app --arquitetura workflow "Faça meu planejamento financeiro."
    python -m src.app --arquitetura agente "O arroz ficou mais caro?"
    python -m src.app --arquitetura multiagente      # modo interativo

As credenciais do modelo vêm do ambiente ou do arquivo .env (veja .env.example).
"""

import argparse
import sys
from typing import Callable, Dict, List, Optional

from langchain_core.messages import AIMessage

from src.agents.multi_agent import build_multi_agent
from src.agents.single_agent import build_single_agent, load_transactions
from src.schemas.models import NFE
from src.workflow.graph.builder import build_workflow

ARQUITETURAS: Dict[str, Callable[[], object]] = {
    "workflow": build_workflow,
    "agente": build_single_agent,
    "multiagente": build_multi_agent,
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.app",
        description="Pergunte ao assistente financeiro sobre as notas fiscais de data/notas_fiscais.json.",
    )
    parser.add_argument(
        "pergunta",
        nargs="?",
        help="Pergunta ao assistente. Sem ela, abre o modo interativo.",
    )
    parser.add_argument(
        "-a",
        "--arquitetura",
        choices=sorted(ARQUITETURAS),
        default="workflow",
        help="Arquitetura que responde à pergunta (padrão: workflow).",
    )
    parser.add_argument(
        "-d",
        "--detalhes",
        action="store_true",
        help="Mostra a rota do guardrail, a intenção e as ferramentas chamadas.",
    )
    return parser.parse_args(argv)


def tools_called(result: Dict[str, object]) -> List[str]:
    messages = result.get("messages") or []
    return [
        call["name"]
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]


def ask(graph, question: str, transactions: List[NFE], details: bool) -> None:
    result: Dict[str, object] = graph.invoke(
        {"user_query": question, "transactions": transactions}
    )
    print(result.get("assistant_response", ""))
    if details:
        print("\n--- detalhes ---")
        print(f"guardrail: {result.get('guard_route')}")
        print(f"intenção: {result.get('intent')}")
        if "verification_attempts" in result:
            print(f"verificações: {result.get('verification_attempts')}")
        if "messages" in result:
            print(f"ferramentas: {', '.join(tools_called(result)) or 'nenhuma'}")


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    transactions: List[NFE] = load_transactions()

    try:
        graph = ARQUITETURAS[args.arquitetura]()
        if args.pergunta:
            ask(graph, args.pergunta, transactions, args.detalhes)
            return 0

        print(f"Assistente financeiro ({args.arquitetura}). Digite 'sair' para encerrar.")
        while True:
            try:
                question = input("\nVocê: ").strip()
            except EOFError:
                break
            if question.lower() in {"sair", "exit", "quit"}:
                break
            if question:
                print("\nAssistente: ", end="")
                ask(graph, question, transactions, args.detalhes)
        return 0
    except ValueError as error:
        # Configuração ausente (ex.: chave ou modelo do provedor) chega como ValueError
        print(f"Erro: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
