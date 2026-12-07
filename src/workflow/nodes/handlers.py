from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.schemas.models import FinancialIntent, FinancialPlanningState, NFE
from src.workflow.nodes.guard_router import contains_keyword, normalize_query


CENT: Decimal = Decimal("0.01")


# #### Nó 1: Classificação de intenção
HISTORY_INTENT_KEYWORDS: Set[str] = {
    "historico", "historicos", "tendencia", "evolucao", "pico", "picos",
    "depressao", "entradas", "saidas", "consumo", "comparar", "comparacao",
    "ultimos meses", "meses anteriores", "ao longo do tempo", "preco", "precos",
}


def classify_intent(state: FinancialPlanningState) -> FinancialPlanningState:
    user_query: Optional[str] = state.get("user_query")
    if user_query is None:
        raise ValueError("State must include user_query.")

    normalized_query: str = normalize_query(user_query)
    intent: FinancialIntent = "plan_current_month"
    if contains_keyword(normalized_query, HISTORY_INTENT_KEYWORDS):
        intent = "analyze_history"

    return {"intent": intent}


# #### Nó 2: Planejamento financeiro
def get_transactions(state: FinancialPlanningState) -> Sequence[NFE]:
    transactions: Optional[Sequence[NFE]] = state.get("transactions")
    if not transactions:
        raise ValueError("At least one transaction is required.")
    return transactions


def calculate_financial_totals(
    transactions: Sequence[NFE],
) -> Tuple[Decimal, Decimal, Decimal, Optional[datetime]]:
    """Totalize movements and find the first timestamp with a negative balance."""
    total_income: Decimal = Decimal("0.00")
    total_expenses: Decimal = Decimal("0.00")
    cash_flow_by_datetime: Dict[datetime, Decimal] = {}

    transaction: NFE
    for transaction in transactions:
        amount: Decimal = transaction.valor_total_nota
        movement_time: datetime = transaction.data_emissao
        if transaction.tipo_movimentacao == "entrada":
            total_income += amount
            cash_flow_by_datetime[movement_time] = (
                cash_flow_by_datetime.get(movement_time, Decimal("0.00")) + amount
            )
        else:
            total_expenses += amount
            cash_flow_by_datetime[movement_time] = (
                cash_flow_by_datetime.get(movement_time, Decimal("0.00")) - amount
            )

    running_balance: Decimal = Decimal("0.00")
    first_negative_time: Optional[datetime] = None
    movement_time: datetime
    for movement_time in sorted(cash_flow_by_datetime):
        running_balance += cash_flow_by_datetime[movement_time]
        if running_balance < 0 and first_negative_time is None:
            first_negative_time = movement_time

    final_balance: Decimal = total_income - total_expenses
    return total_income, total_expenses, final_balance, first_negative_time


def perform_financial_planning(
    state: FinancialPlanningState,
) -> FinancialPlanningState:
    """Return a deterministic cash-flow update for the graph state."""
    total_income: Decimal
    total_expenses: Decimal
    final_balance: Decimal
    first_negative_time: Optional[datetime]
    total_income, total_expenses, final_balance, first_negative_time = (
        calculate_financial_totals(get_transactions(state))
    )
    has_balance_risk: bool = first_negative_time is not None

    if first_negative_time is not None:
        risk_summary: str = (
            "Risco identificado: as saídas acumuladas ultrapassaram as entradas "
            f"em {first_negative_time.isoformat()}; o cálculo assume saldo inicial "
            "de R$ 0,00."
        )
    else:
        risk_summary = (
            "Não foi identificado saldo acumulado negativo; o cálculo assume "
            "saldo inicial de R$ 0,00."
        )

    tips: List[str] = [
        "Separe uma reserva de emergência antes de ampliar os gastos variáveis.",
        "Defina limites mensais para delivery e lazer e revise esses gastos toda semana.",
        "Programe as contas recorrentes considerando as datas de recebimento.",
    ]
    return {
        "total_entradas": float(total_income.quantize(CENT)),
        "total_saidas": float(total_expenses.quantize(CENT)),
        "saldo_final": float(final_balance.quantize(CENT)),
        "saldo_inicial_assumido": 0.0,
        "risco_divida_superar_saldo": has_balance_risk,
        "data_primeiro_risco": (
            first_negative_time.isoformat() if first_negative_time is not None else None
        ),
        "resumo_risco": risk_summary,
        "dicas_organizacao_financeira": tips,
    }


# #### Nó 3: Análise do histórico de entradas e saídas
def aggregate_monthly_cash_flow(
    transactions: Sequence[NFE],
) -> Tuple[Dict[str, Decimal], Dict[str, Decimal]]:
    monthly_income: Dict[str, Decimal] = {}
    monthly_expenses: Dict[str, Decimal] = {}
    transaction: NFE
    for transaction in transactions:
        month: str = transaction.data_emissao.strftime("%Y-%m")
        monthly_income.setdefault(month, Decimal("0.00"))
        monthly_expenses.setdefault(month, Decimal("0.00"))
        if transaction.tipo_movimentacao == "entrada":
            monthly_income[month] += transaction.valor_total_nota
        else:
            monthly_expenses[month] += transaction.valor_total_nota
    return monthly_income, monthly_expenses


def analyze_income_expense_history(
    state: FinancialPlanningState,
) -> FinancialPlanningState:
    transactions: Sequence[NFE] = get_transactions(state)
    monthly_income, monthly_expenses = aggregate_monthly_cash_flow(transactions)
    ordered_months: List[str] = sorted(monthly_expenses)
    peak_month: str = max(ordered_months, key=lambda month: monthly_expenses[month])
    lowest_month: str = min(ordered_months, key=lambda month: monthly_expenses[month])
    months_with_deficit: List[str] = [
        month
        for month in ordered_months
        if monthly_expenses[month] > monthly_income[month]
    ]
    deficit_summary: str
    if months_with_deficit:
        deficit_summary = (
            f"As saídas superaram as entradas em {len(months_with_deficit)} "
            f"de {len(ordered_months)} meses."
        )
    else:
        deficit_summary = "As entradas cobriram as saídas em todos os meses."
    history_summary: str = (
        f"Pico de gastos em {peak_month}; menor gasto em {lowest_month}. "
        f"{deficit_summary}"
    )

    return {
        "historico_entradas_mensais": {
            month: float(monthly_income[month].quantize(CENT))
            for month in sorted(monthly_income)
        },
        "historico_saidas_mensais": {
            month: float(monthly_expenses[month].quantize(CENT))
            for month in ordered_months
        },
        "saldo_mensal": {
            month: float((monthly_income[month] - monthly_expenses[month]).quantize(CENT))
            for month in ordered_months
        },
        "mes_pico_gastos": peak_month,
        "valor_pico_gastos": float(monthly_expenses[peak_month].quantize(CENT)),
        "mes_menor_gasto": lowest_month,
        "valor_menor_gasto": float(monthly_expenses[lowest_month].quantize(CENT)),
        "meses_saidas_superam_entradas": months_with_deficit,
        "resumo_historico": history_summary,
    }
