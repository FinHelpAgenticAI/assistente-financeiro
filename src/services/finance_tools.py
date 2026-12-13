"""Ferramentas dos agentes: os cálculos de finance.py expostos ao modelo.

As notas chegam por InjectedState, então o modelo nunca vê nem escreve a lista
de transações; ele só escolhe a ferramenta e os filtros. Os nomes, descrições e
argumentos das ferramentas ficam em português porque o modelo os lê.
"""

import json
from typing import Annotated, Dict, Optional, Sequence

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.schemas.models import NFE
from src.services.finance import (
    analyze_income_expense_history,
    item_price_variation,
    perform_financial_planning,
    query_expenses,
)

Transactions = Annotated[Sequence[NFE], InjectedState("transactions")]
ToolCallId = Annotated[str, InjectedToolCallId]


def _build_tool_response(
    result: Dict[str, object],
    tool_call_id: str,
    state_update: Optional[Dict[str, object]] = None,
) -> Command:
    """Devolve o resultado ao modelo e grava os fatos no estado, com as mesmas chaves do workflow.

    No agente, intent registra qual ferramenta ele escolheu, no lugar do classificador do workflow.
    """
    message = ToolMessage(
        json.dumps(result, ensure_ascii=False, default=str), tool_call_id=tool_call_id
    )
    return Command(update={**(state_update or {}), "messages": [message]})


@tool("calcular_planejamento_financeiro")
def calculate_financial_plan(transactions: Transactions, tool_call_id: ToolCallId) -> Command:
    """Calcula o total de entradas, de saídas e o saldo de todas as notas, e diz se em algum momento
    o saldo acumulado ficou negativo (risco de dívida). Use para planejamento e situação atual."""
    result = perform_financial_planning(transactions)
    return _build_tool_response(result, tool_call_id, {**result, "intent": "plan_current_month"})


@tool("analisar_historico_mensal")
def analyze_monthly_history(transactions: Transactions, tool_call_id: ToolCallId) -> Command:
    """Calcula entradas, saídas e saldo de cada mês, o mês de maior e de menor gasto e os meses
    em que as saídas superaram as entradas. Use para histórico, tendência e comparação entre meses."""
    result = analyze_income_expense_history(transactions)
    return _build_tool_response(result, tool_call_id, {**result, "intent": "analyze_history"})


@tool("consultar_gastos")
def get_expenses(
    transactions: Transactions,
    tool_call_id: ToolCallId,
    categoria: Optional[str] = None,
    mes: Optional[str] = None,
    estabelecimento: Optional[str] = None,
) -> Command:
    """Soma os gastos (saídas) filtrando por categoria (ex.: restaurantes_delivery, alimentacao,
    transporte, saude, entretenimento, assinaturas, moradia, viagem), por mês (AAAA-MM) e por
    estabelecimento, e mostra o total por categoria e as maiores notas. Todos os filtros são opcionais."""
    return _build_tool_response(
        query_expenses(transactions, categoria, mes, estabelecimento), tool_call_id
    )


@tool("variacao_preco_item")
def get_item_price_variation(
    item: str, transactions: Transactions, tool_call_id: ToolCallId
) -> Command:
    """Mostra como o preço unitário de um produto (ex.: "arroz", "café", "streaming") mudou ao longo
    das compras: primeiro e último preço, menor e maior preço e variação percentual."""
    return _build_tool_response(item_price_variation(transactions, item), tool_call_id)


PLANNING_TOOLS = [calculate_financial_plan, analyze_monthly_history]
EXPENSE_TOOLS = [get_expenses, get_item_price_variation]
FINANCE_TOOLS = PLANNING_TOOLS + EXPENSE_TOOLS
