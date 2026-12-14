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


class ToolResult(TypedDict):
    """Resultado de uma ferramenta lido da ToolMessage: o nome da ferramenta e o dicionário que ela devolveu."""

    tool: str
    result: Dict[str, object]


class FinancialRequest(BaseModel):
    """Um cálculo pedido ao workflow: a intenção e os filtros da ferramenta (o modelo lê as descrições)."""

    intent: FinancialIntent = Field(
        description=(
            "plan_current_month: totais de entradas, saídas, saldo e planejamento, ou gastos sem filtro; "
            "analyze_history: evolução mês a mês, meses de maior ou menor gasto, meses no vermelho; "
            "query_spending: gastos filtrados por categoria, mês ou estabelecimento; "
            "price_variation: variação do preço de um produto citado no pedido ou na conversa."
        )
    )
    category: Optional[str] = Field(default=None, description="Categoria de gasto, uma das categorias disponíveis.")
    month: Optional[str] = Field(default=None, description="Mês no formato AAAA-MM, um dos meses disponíveis.")
    establishment: Optional[str] = Field(default=None, description="Nome do estabelecimento.")
    item: Optional[str] = Field(default=None, description="Produto, para variação de preço (ex.: arroz).")


class RequestClassification(BaseModel):
    """Classificação do pedido no workflow, lido junto com a conversa anterior."""

    related_to_finances: bool = Field(description="Se o pedido, interpretado com a conversa anterior, trata de finanças pessoais ou das notas fiscais do usuário.")
    requests: List[FinancialRequest] = Field(
        default_factory=list,
        description="Um cálculo por consulta necessária: duas categorias, dois meses ou dois produtos geram dois cálculos. Vazio se o pedido não trata de finanças.",
    )


class ToolRequest(TypedDict):
    """Chamada de ferramenta decidida pela classificação: a intenção e os argumentos da ferramenta."""

    intent: FinancialIntent
    arguments: Dict[str, str]


class FinancialPlanningState(TypedDict, total=False):
    """Estado comum às três arquiteturas.

    Os resultados das ferramentas não ficam em campos próprios: cada um está no
    artifact da ToolMessage correspondente (veja src.utils.messages.get_tool_results).
    """

    user_query: str
    messages: Annotated[List[AnyMessage], add_messages]
    guard_route: GuardRoute
    # Só o workflow classifica o pedido; nos agentes, quem escolhe as ferramentas é o modelo
    tool_requests: List[ToolRequest]
    transactions: Sequence[NFE]
    assistant_response: str
    # Ciclo de verificação da resposta, comum às três arquiteturas
    response_verified: bool
    verification_attempts: int
    verification_feedback: str


# Campos de cada pergunta: o guardrail de entrada os zera, para que uma conversa com checkpointer não devolva os da pergunta anterior
TURN_STATE_RESET: FinancialPlanningState = {"tool_requests": [], "response_verified": False, "verification_attempts": 0, "verification_feedback": ""}
