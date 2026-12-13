"""Linha de comando do assistente financeiro.

Uso:
    python -m src.app --arquitetura workflow "Faça meu planejamento financeiro."
    python -m src.app --arquitetura agente "O arroz ficou mais caro?"
    python -m src.app --arquitetura multiagente      # modo interativo

As credenciais do modelo vêm do ambiente ou do arquivo .env (veja .env.example).
"""

import sys
from typing import List, Optional

from src.data import load_transactions
from src.utils.cli import ARCHITECTURES, ask, describe_error, parse_args


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    transactions = load_transactions()

    try:
        graph = ARCHITECTURES[args.arquitetura]()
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
        # Credenciais ausentes chegam como ValidationError, subclasse de ValueError
        print(f"Erro: {describe_error(error)}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
