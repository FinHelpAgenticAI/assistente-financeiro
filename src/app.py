"""Linha de comando do assistente financeiro.

Uso:
    python -m src.app --arquitetura workflow "Faça meu planejamento financeiro."
    python -m src.app --arquitetura agente "O arroz ficou mais caro?"
    python -m src.app --arquitetura multiagente      # modo interativo

As credenciais do modelo vêm do ambiente ou do arquivo .env (veja .env.example).

Uso em código (base para outras interfaces, como uma aplicação web):

    from src.architectures.multi_agent import build_multi_agent
    from src.architectures.single_agent import build_single_agent
    from src.architectures.workflow import build_workflow
    from src.data import load_transactions

    # Monte cada grafo uma vez (ex.: ao iniciar o servidor) e reutilize em todas as requisições.
    # Sem credenciais no ambiente ou no .env, a montagem falha com ValidationError (subclasse de ValueError).
    workflow = build_workflow()
    agent = build_single_agent()
    multi_agent = build_multi_agent()

    # "transactions" é opcional: sem ele, o grafo carrega data/notas_fiscais.json.
    transactions = load_transactions()
    result = agent.invoke({"user_query": "Quanto gastei com alimentação?", "transactions": transactions})
    result["assistant_response"]  # resposta final, já sem dados sensíveis
    result["guard_route"]         # "in_scope", "blocked_sensitive" ou "off_topic"

    # Os números calculados não ficam em campos do estado: cada ferramenta os guarda na sua ToolMessage.
    from src.utils.messages import get_tool_results
    get_tool_results(result["messages"])  # [{"tool": "consultar_gastos", "result": {"total_gasto": ..., ...}}, ...]

    # Conversa com memória: as três arquiteturas aceitam checkpointer.
    from langgraph.checkpoint.memory import InMemorySaver
    agent = build_single_agent(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "id-da-conversa"}}
    agent.invoke({"user_query": "Como está meu planejamento financeiro?"}, config)
    agent.invoke({"user_query": "E o meu histórico mensal?"}, config)

    # Outro modelo (ex.: testes): build_workflow(adapter=LLMAdapter(settings=..., chat_model=...))
"""

import sys
from typing import List, Optional

from langgraph.checkpoint.memory import InMemorySaver

from src.data import load_transactions
from src.utils.cli import ARCHITECTURES, ask, describe_error, parse_args


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    transactions = load_transactions()

    try:
        # O checkpointer guarda a conversa do modo interativo, para perguntas como "E em novembro?"
        graph = ARCHITECTURES[args.arquitetura](checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "linha-de-comando"}}
        if args.pergunta:
            ask(graph, args.pergunta, transactions, args.detalhes, config)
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
                ask(graph, question, transactions, args.detalhes, config)
        return 0
    except ValueError as error:
        # Credenciais ausentes chegam como ValidationError, subclasse de ValueError
        print(f"Erro: {describe_error(error)}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
