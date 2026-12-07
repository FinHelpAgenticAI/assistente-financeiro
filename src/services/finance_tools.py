"""Ferramentas financeiras compartilhadas pelas três arquiteturas.

As contas são feitas em código, sobre as notas do estado; o modelo só escolhe
qual ferramenta chamar e com quais filtros. As notas chegam por InjectedState,
então o modelo nunca vê nem escreve a lista inteira de transações.
"""

import json
import unicodedata
from decimal import Decimal
from typing import Annotated, Dict, List, Optional, Sequence

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.schemas.models import NFE
from src.workflow.nodes.handlers import (
    analyze_income_expense_history,
    perform_financial_planning,
)

CENT: Decimal = Decimal("0.01")


def _normalizar(texto: str) -> str:
    sem_acentos = unicodedata.normalize("NFKD", texto.casefold())
    return "".join(c for c in sem_acentos if not unicodedata.combining(c)).strip()


def _reais(valor: Decimal) -> float:
    return float(valor.quantize(CENT))


def consultar_gastos(
    transactions: Sequence[NFE],
    categoria: Optional[str] = None,
    mes: Optional[str] = None,
    estabelecimento: Optional[str] = None,
) -> Dict[str, object]:
    """Soma as saídas filtradas e agrupa por categoria. mes no formato AAAA-MM."""
    filtradas: List[NFE] = []
    for nota in transactions:
        if nota.tipo_movimentacao != "saida":
            continue
        if categoria and _normalizar(categoria) not in _normalizar(nota.categoria_principal):
            continue
        if mes and nota.data_emissao.strftime("%Y-%m") != mes:
            continue
        nome = nota.estabelecimento.get("nome", "")
        if estabelecimento and _normalizar(estabelecimento) not in _normalizar(nome):
            continue
        filtradas.append(nota)

    por_categoria: Dict[str, Decimal] = {}
    for nota in filtradas:
        por_categoria[nota.categoria_principal] = (
            por_categoria.get(nota.categoria_principal, Decimal("0.00")) + nota.valor_total_nota
        )
    maiores = sorted(filtradas, key=lambda n: n.valor_total_nota, reverse=True)[:5]
    return {
        "filtros": {"categoria": categoria, "mes": mes, "estabelecimento": estabelecimento},
        "quantidade_notas": len(filtradas),
        "total_gasto": _reais(sum((n.valor_total_nota for n in filtradas), Decimal("0.00"))),
        "gasto_por_categoria": {
            c: _reais(v) for c, v in sorted(por_categoria.items(), key=lambda kv: kv[1], reverse=True)
        },
        # Só o nome do estabelecimento: CNPJ e texto do cupom ficam fora do que o modelo lê
        "maiores_notas": [
            {
                "data": n.data_emissao.strftime("%Y-%m-%d"),
                "estabelecimento": n.estabelecimento.get("nome", ""),
                "categoria": n.categoria_principal,
                "valor": _reais(n.valor_total_nota),
            }
            for n in maiores
        ],
        "categorias_disponiveis": sorted({n.categoria_principal for n in transactions}),
    }


def variacao_preco_item(transactions: Sequence[NFE], item: str) -> Dict[str, object]:
    """Preço unitário de um item ao longo das compras: primeiro, último, mínimo, máximo e variação."""
    busca = _normalizar(item)
    compras = []
    for nota in transactions:
        for produto in nota.itens:
            if busca in _normalizar(produto.descricao):
                compras.append((nota.data_emissao, produto.descricao, produto.valor_unitario))
    if not compras:
        itens = sorted({p.descricao for n in transactions if n.tipo_movimentacao == "saida" for p in n.itens})
        return {"item": item, "encontrado": False, "itens_disponiveis": itens}

    compras.sort(key=lambda c: c[0])
    primeiro, ultimo = compras[0], compras[-1]
    minimo = min(compras, key=lambda c: c[2])
    maximo = max(compras, key=lambda c: c[2])
    variacao = (ultimo[2] - primeiro[2]) / primeiro[2] * 100 if primeiro[2] else Decimal("0")
    return {
        "item": primeiro[1],
        "encontrado": True,
        "compras": len(compras),
        "primeiro_preco": {"data": primeiro[0].strftime("%Y-%m-%d"), "valor": _reais(primeiro[2])},
        "ultimo_preco": {"data": ultimo[0].strftime("%Y-%m-%d"), "valor": _reais(ultimo[2])},
        "menor_preco": {"data": minimo[0].strftime("%Y-%m-%d"), "valor": _reais(minimo[2])},
        "maior_preco": {"data": maximo[0].strftime("%Y-%m-%d"), "valor": _reais(maximo[2])},
        "variacao_percentual": float(Decimal(variacao).quantize(Decimal("0.1"))),
    }


def _resposta(resultado: Dict[str, object], tool_call_id: str, fatos: Optional[Dict] = None) -> Command:
    """Devolve o resultado ao modelo e grava os fatos no estado, com as mesmas chaves do workflow.

    No agente, intent registra qual ferramenta ele escolheu, no lugar do classificador do workflow.
    """
    update = dict(fatos or {})
    update["messages"] = [
        ToolMessage(json.dumps(resultado, ensure_ascii=False, default=str), tool_call_id=tool_call_id)
    ]
    return Command(update=update)


@tool
def calcular_planejamento_financeiro(
    transactions: Annotated[Sequence[NFE], InjectedState("transactions")],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Calcula o total de entradas, de saídas e o saldo de todas as notas, e diz se em algum momento
    o saldo acumulado ficou negativo (risco de dívida). Use para planejamento e situação atual."""
    resultado = perform_financial_planning({"transactions": transactions})
    return _resposta(resultado, tool_call_id, {**resultado, "intent": "plan_current_month"})


@tool
def analisar_historico_mensal(
    transactions: Annotated[Sequence[NFE], InjectedState("transactions")],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Calcula entradas, saídas e saldo de cada mês, o mês de maior e de menor gasto e os meses
    em que as saídas superaram as entradas. Use para histórico, tendência e comparação entre meses."""
    resultado = analyze_income_expense_history({"transactions": transactions})
    return _resposta(resultado, tool_call_id, {**resultado, "intent": "analyze_history"})


@tool("consultar_gastos")
def consultar_gastos_tool(
    transactions: Annotated[Sequence[NFE], InjectedState("transactions")],
    tool_call_id: Annotated[str, InjectedToolCallId],
    categoria: Optional[str] = None,
    mes: Optional[str] = None,
    estabelecimento: Optional[str] = None,
) -> Command:
    """Soma os gastos (saídas) filtrando por categoria (ex.: restaurantes_delivery, alimentacao,
    transporte, saude, entretenimento, assinaturas, moradia, viagem), por mês (AAAA-MM) e por
    estabelecimento, e mostra o total por categoria e as maiores notas. Todos os filtros são opcionais."""
    resultado = consultar_gastos(transactions, categoria, mes, estabelecimento)
    return _resposta(resultado, tool_call_id)


@tool("variacao_preco_item")
def variacao_preco_item_tool(
    item: str,
    transactions: Annotated[Sequence[NFE], InjectedState("transactions")],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Mostra como o preço unitário de um produto (ex.: "arroz", "café", "streaming") mudou ao longo
    das compras: primeiro e último preço, menor e maior preço e variação percentual."""
    resultado = variacao_preco_item(transactions, item)
    return _resposta(resultado, tool_call_id)


FERRAMENTAS = [
    calcular_planejamento_financeiro,
    analisar_historico_mensal,
    consultar_gastos_tool,
    variacao_preco_item_tool,
]
