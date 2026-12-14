"""Ferramentas das três arquiteturas: os cálculos de finance.py expostos ao modelo.

As notas chegam por InjectedState, então o modelo nunca vê nem escreve a lista
de transações; ele só escolhe a ferramenta e os filtros. Os nomes, descrições e
argumentos das ferramentas ficam em português porque o modelo os lê.

Cada ferramenta devolve o resultado em JSON para o modelo e o mesmo dicionário
no artifact da ToolMessage, de onde o código o lê (get_tool_results). Nenhuma
ferramenta grava no estado, então chamadas repetidas em paralelo não colidem.
"""

import json
from typing import Annotated, Dict, Optional, Sequence, Tuple

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from src.schemas.models import NFE
from src.services.finance import analyze_income_expense_history, item_price_variation, perform_financial_planning, query_expenses

Transactions = Annotated[Sequence[NFE], InjectedState("transactions")]
ToolResponse = Tuple[str, Dict[str, object]]


def _build_tool_response(result: Dict[str, object]) -> ToolResponse:
    """Conteúdo que o modelo lê (JSON) e artifact que o código lê (o próprio dicionário)."""
    return json.dumps(result, ensure_ascii=False, default=str), result


@tool("calcular_planejamento_financeiro", response_format="content_and_artifact")
def calculate_financial_plan(transactions: Transactions) -> ToolResponse:
    """Calcula o total de entradas, de saídas e o saldo de todas as notas, e diz se em algum momento
    o saldo acumulado ficou negativo (risco de dívida). Use para planejamento e situação atual."""
    return _build_tool_response(perform_financial_planning(transactions))


@tool("analisar_historico_mensal", response_format="content_and_artifact")
def analyze_monthly_history(transactions: Transactions) -> ToolResponse:
    """Calcula entradas, saídas e saldo de cada mês, o mês de maior e de menor gasto e os meses
    em que as saídas superaram as entradas. Use para histórico, tendência e comparação entre meses."""
    return _build_tool_response(analyze_income_expense_history(transactions))


@tool("consultar_gastos", response_format="content_and_artifact")
def get_expenses(transactions: Transactions, categoria: Optional[str] = None, mes: Optional[str] = None, estabelecimento: Optional[str] = None) -> ToolResponse:
    """Soma os gastos (saídas) filtrando por categoria (ex.: restaurantes_delivery, alimentacao,
    transporte, saude, entretenimento, assinaturas, moradia, viagem), por mês (AAAA-MM) e por
    estabelecimento, e mostra o total por categoria e as maiores notas. Todos os filtros são opcionais."""
    return _build_tool_response(query_expenses(transactions, categoria, mes, estabelecimento))


@tool("variacao_preco_item", response_format="content_and_artifact")
def get_item_price_variation(item: str, transactions: Transactions) -> ToolResponse:
    """Mostra como o preço unitário de um produto (ex.: "arroz", "café", "streaming") mudou ao longo
    das compras: primeiro e último preço, menor e maior preço e variação percentual."""
    return _build_tool_response(item_price_variation(transactions, item))


PLANNING_TOOLS = [calculate_financial_plan, analyze_monthly_history]
EXPENSE_TOOLS = [get_expenses, get_item_price_variation]
FINANCE_TOOLS = PLANNING_TOOLS + EXPENSE_TOOLS
