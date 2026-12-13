from datetime import datetime
from decimal import Decimal
from typing import Annotated, Dict, List, Literal, Optional, Sequence, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


GuardRoute = Literal["in_scope", "blocked_sensitive", "off_topic"]
# Arquiteturas comparadas no projeto (nomes usados na CLI e na API)
Architecture = Literal["workflow", "agente", "multiagente"]
FinancialIntent = Literal["plan_current_month", "analyze_history", "query_spending", "price_variation"]


def _last_value(_current: object, new: object) -> object:
    return new


class ItemNFE(BaseModel):
    codigo: str
    descricao: str
    categoria_item: str
    quantidade: float = Field(gt=0)
    unidade: str
    valor_unitario: Decimal = Field(ge=0)
    valor_total: Decimal = Field(ge=0)
    marca: str
    detalhes_produto: str


class NFE(BaseModel):
    nota_id: str
    tipo_movimentacao: Literal["entrada", "saida"]
    data_emissao: datetime
    estabelecimento: dict[str, str]
    categoria_principal: str
    forma_pagamento: str
    itens: list[ItemNFE]
    valor_desconto: Decimal = Field(ge=0)
    valor_total_nota: Decimal = Field(ge=0)
    texto_ocr_simulado: str


class FinancialPlanningState(TypedDict, total=False):
    user_query: str
    messages: Annotated[List[AnyMessage], add_messages]
    guard_route: GuardRoute
    # Reducer evita InvalidUpdateError quando ferramentas chamam em paralelo no mesmo passo
    intent: Annotated[FinancialIntent, _last_value]
    assistant_response: str
    response_verified: bool
    verification_attempts: int
    verification_feedback: str
    transactions: Sequence[NFE]
    total_entradas: float
    total_saidas: float
    saldo_final: float
    saldo_inicial_assumido: float
    risco_divida_superar_saldo: bool
    data_primeiro_risco: Optional[str]
    resumo_risco: str
    dicas_organizacao_financeira: List[str]
    historico_entradas_mensais: Dict[str, float]
    historico_saidas_mensais: Dict[str, float]
    saldo_mensal: Dict[str, float]
    mes_pico_gastos: str
    valor_pico_gastos: float
    mes_menor_gasto: str
    valor_menor_gasto: float
    meses_saidas_superam_entradas: List[str]
    resumo_historico: str
    # Workflow: filtros extraídos da pergunta (categoria, mes, estabelecimento) para consultar_gastos
    filtros_gastos: Dict[str, Optional[str]]
    # Workflow: resultados de consultar_gastos e variacao_preco_item (incluem os filtros/item usados)
    resultado_consulta_gastos: Dict[str, object]
    resultado_variacao_preco: Dict[str, object]