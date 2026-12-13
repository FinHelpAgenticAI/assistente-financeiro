"""Cálculos financeiros determinísticos, comuns às três arquiteturas.

O workflow chama estas funções diretamente nos nós; os agentes as recebem
embrulhadas como ferramentas em finance_tools.py. As chaves dos resultados
ficam em português porque o modelo as lê para redigir a resposta.
"""

from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

from src.guardrails import normalize_query
from src.schemas.models import NFE

CENT = Decimal("0.01")
ZERO = Decimal("0.00")
TOP_EXPENSES_LIMIT = 5

FINANCIAL_TIPS: List[str] = [
    "Separe uma reserva de emergência antes de ampliar os gastos variáveis.",
    "Defina limites mensais para delivery e lazer e revise esses gastos toda semana.",
    "Programe as contas recorrentes considerando as datas de recebimento.",
]


def to_reais(value: Decimal) -> float:
    return float(value.quantize(CENT))


def _date(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d")


# Planejamento financeiro
def calculate_financial_totals(
    transactions: Sequence[NFE],
) -> Tuple[Decimal, Decimal, Optional[datetime]]:
    """Totaliza entradas e saídas e encontra o primeiro momento com saldo acumulado negativo."""
    total_income = ZERO
    total_expenses = ZERO
    cash_flow_by_moment: Dict[datetime, Decimal] = {}
    for transaction in transactions:
        amount = transaction.valor_total_nota
        if transaction.tipo_movimentacao == "entrada":
            total_income += amount
        else:
            total_expenses += amount
            amount = -amount
        moment = transaction.data_emissao
        cash_flow_by_moment[moment] = cash_flow_by_moment.get(moment, ZERO) + amount

    running_balance = ZERO
    for moment in sorted(cash_flow_by_moment):
        running_balance += cash_flow_by_moment[moment]
        if running_balance < 0:
            return total_income, total_expenses, moment
    return total_income, total_expenses, None


def perform_financial_planning(transactions: Sequence[NFE]) -> Dict[str, object]:
    total_income, total_expenses, first_negative_moment = calculate_financial_totals(
        transactions
    )
    if first_negative_moment is not None:
        risk_summary = (
            "Risco identificado: as saídas acumuladas ultrapassaram as entradas "
            f"em {first_negative_moment.isoformat()}; o cálculo assume saldo inicial "
            "de R$ 0,00."
        )
    else:
        risk_summary = (
            "Não foi identificado saldo acumulado negativo; o cálculo assume "
            "saldo inicial de R$ 0,00."
        )
    return {
        "total_entradas": to_reais(total_income),
        "total_saidas": to_reais(total_expenses),
        "saldo_final": to_reais(total_income - total_expenses),
        "saldo_inicial_assumido": 0.0,
        "risco_divida_superar_saldo": first_negative_moment is not None,
        "data_primeiro_risco": (
            first_negative_moment.isoformat() if first_negative_moment else None
        ),
        "resumo_risco": risk_summary,
        "dicas_organizacao_financeira": list(FINANCIAL_TIPS),
    }


# Histórico mensal de entradas e saídas
def aggregate_monthly_cash_flow(
    transactions: Sequence[NFE],
) -> Tuple[Dict[str, Decimal], Dict[str, Decimal]]:
    monthly_income: Dict[str, Decimal] = {}
    monthly_expenses: Dict[str, Decimal] = {}
    for transaction in transactions:
        month = transaction.data_emissao.strftime("%Y-%m")
        monthly_income.setdefault(month, ZERO)
        monthly_expenses.setdefault(month, ZERO)
        if transaction.tipo_movimentacao == "entrada":
            monthly_income[month] += transaction.valor_total_nota
        else:
            monthly_expenses[month] += transaction.valor_total_nota
    return monthly_income, monthly_expenses


def analyze_income_expense_history(transactions: Sequence[NFE]) -> Dict[str, object]:
    monthly_income, monthly_expenses = aggregate_monthly_cash_flow(transactions)
    months = sorted(monthly_expenses)
    peak_month = max(months, key=lambda month: monthly_expenses[month])
    lowest_month = min(months, key=lambda month: monthly_expenses[month])
    deficit_months = [
        month for month in months if monthly_expenses[month] > monthly_income[month]
    ]
    if deficit_months:
        deficit_summary = (
            f"As saídas superaram as entradas em {len(deficit_months)} "
            f"de {len(months)} meses."
        )
    else:
        deficit_summary = "As entradas cobriram as saídas em todos os meses."

    return {
        "historico_entradas_mensais": {
            month: to_reais(monthly_income[month]) for month in sorted(monthly_income)
        },
        "historico_saidas_mensais": {
            month: to_reais(monthly_expenses[month]) for month in months
        },
        "saldo_mensal": {
            month: to_reais(monthly_income[month] - monthly_expenses[month])
            for month in months
        },
        "mes_pico_gastos": peak_month,
        "valor_pico_gastos": to_reais(monthly_expenses[peak_month]),
        "mes_menor_gasto": lowest_month,
        "valor_menor_gasto": to_reais(monthly_expenses[lowest_month]),
        "meses_saidas_superam_entradas": deficit_months,
        "resumo_historico": (
            f"Pico de gastos em {peak_month}; menor gasto em {lowest_month}. "
            f"{deficit_summary}"
        ),
    }


# Consulta de gastos com filtros
def _matches(term: Optional[str], text: str) -> bool:
    return not term or normalize_query(term) in normalize_query(text)


def query_expenses(
    transactions: Sequence[NFE],
    category: Optional[str] = None,
    month: Optional[str] = None,
    establishment: Optional[str] = None,
) -> Dict[str, object]:
    """Soma as saídas filtradas e agrupa por categoria. month no formato AAAA-MM."""
    expenses = [
        transaction
        for transaction in transactions
        if transaction.tipo_movimentacao == "saida"
        and _matches(category, transaction.categoria_principal)
        and (not month or transaction.data_emissao.strftime("%Y-%m") == month)
        and _matches(establishment, transaction.estabelecimento.get("nome", ""))
    ]

    by_category: Dict[str, Decimal] = {}
    for transaction in expenses:
        by_category[transaction.categoria_principal] = (
            by_category.get(transaction.categoria_principal, ZERO)
            + transaction.valor_total_nota
        )
    largest = sorted(expenses, key=lambda t: t.valor_total_nota, reverse=True)
    return {
        "filtros": {"categoria": category, "mes": month, "estabelecimento": establishment},
        "quantidade_notas": len(expenses),
        "total_gasto": to_reais(sum((t.valor_total_nota for t in expenses), ZERO)),
        "gasto_por_categoria": {
            name: to_reais(value)
            for name, value in sorted(by_category.items(), key=lambda kv: kv[1], reverse=True)
        },
        # Só o nome do estabelecimento: CNPJ e texto do cupom ficam fora do que o modelo lê
        "maiores_notas": [
            {
                "data": _date(t.data_emissao),
                "estabelecimento": t.estabelecimento.get("nome", ""),
                "categoria": t.categoria_principal,
                "valor": to_reais(t.valor_total_nota),
            }
            for t in largest[:TOP_EXPENSES_LIMIT]
        ],
        "categorias_disponiveis": sorted({t.categoria_principal for t in transactions}),
    }


# Variação de preço de um item
Purchase = Tuple[datetime, str, Decimal]  # (data, descrição, preço unitário)


def _price_point(purchase: Purchase) -> Dict[str, object]:
    return {"data": _date(purchase[0]), "valor": to_reais(purchase[2])}


def item_price_variation(transactions: Sequence[NFE], item: str) -> Dict[str, object]:
    """Preço unitário de um item ao longo das compras: primeiro, último, mínimo, máximo e variação."""
    purchases = sorted(
        (
            (transaction.data_emissao, product.descricao, product.valor_unitario)
            for transaction in transactions
            for product in transaction.itens
            if _matches(item, product.descricao)
        ),
        key=lambda purchase: purchase[0],
    )
    if not purchases:
        available = sorted(
            {
                product.descricao
                for transaction in transactions
                if transaction.tipo_movimentacao == "saida"
                for product in transaction.itens
            }
        )
        return {"item": item, "encontrado": False, "itens_disponiveis": available}

    first, last = purchases[0], purchases[-1]
    cheapest = min(purchases, key=lambda purchase: purchase[2])
    priciest = max(purchases, key=lambda purchase: purchase[2])
    variation = (last[2] - first[2]) / first[2] * 100 if first[2] else Decimal("0")

    return {
        "item": first[1],
        "encontrado": True,
        "compras": len(purchases),
        "primeiro_preco": _price_point(first),
        "ultimo_preco": _price_point(last),
        "menor_preco": _price_point(cheapest),
        "maior_preco": _price_point(priciest),
        "variacao_percentual": float(Decimal(variation).quantize(Decimal("0.1"))),
    }
