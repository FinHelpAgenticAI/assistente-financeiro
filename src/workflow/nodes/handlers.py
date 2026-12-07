from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict

from src.schemas.models import NFE


CENT: Decimal = Decimal("0.01")


class FinancialPlanningState(TypedDict, total=False):
    transactions: Sequence[NFE]
    total_entradas: float
    total_saidas: float
    saldo_final: float
    saldo_inicial_assumido: float
    risco_divida_superar_saldo: bool
    data_primeiro_risco: Optional[str]
    resumo_risco: str
    dicas_organizacao_financeira: List[str]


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
    transactions: Optional[Sequence[NFE]] = state.get("transactions")
    if not transactions:
        raise ValueError("At least one transaction is required.")

    total_income: Decimal
    total_expenses: Decimal
    final_balance: Decimal
    first_negative_time: Optional[datetime]
    total_income, total_expenses, final_balance, first_negative_time = (
        calculate_financial_totals(transactions)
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