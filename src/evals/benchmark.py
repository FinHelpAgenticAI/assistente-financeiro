import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.schemas.models import NFE
from src.workflow.graph.builder import build_workflow
from src.workflow.nodes.guard_router import normalize_query


ROOT: Path = Path(__file__).resolve().parents[2]
DATA_PATH: Path = ROOT / "data" / "notas_fiscais.json"
MONTHLY_RESTAURANTS_LIMIT: Decimal = Decimal("600.00")


@dataclass
class BenchmarkResult:
    case_id: str
    passed: bool
    expected: str
    actual: str


def load_transactions() -> List[NFE]:
    records: List[Dict[str, object]] = json.loads(
        DATA_PATH.read_text(encoding="utf-8")
    )
    return [NFE.model_validate(record) for record in records]


def run_benchmarks() -> List[BenchmarkResult]:
    transactions: List[NFE] = load_transactions()
    workflow = build_workflow()
    results: List[BenchmarkResult] = []

    last_closed_month: str = (
        (date.today().replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    )
    monthly_records: List[NFE] = [
        transaction
        for transaction in transactions
        if transaction.data_emissao.strftime("%Y-%m") == last_closed_month
    ]
    expected_income: Decimal = sum(
        (
            transaction.valor_total_nota
            for transaction in monthly_records
            if transaction.tipo_movimentacao == "entrada"
        ),
        Decimal("0.00"),
    )
    expected_expenses: Decimal = sum(
        (
            transaction.valor_total_nota
            for transaction in monthly_records
            if transaction.tipo_movimentacao == "saida"
        ),
        Decimal("0.00"),
    )
    expected_balance: Decimal = expected_income - expected_expenses
    planning_result = workflow.invoke(
        {
            "user_query": (
                "Qual foi o total de entradas, total de saidas e o meu saldo "
                "liquido no ultimo mes fechado?"
            ),
            "transactions": transactions,
        }
    )
    planning_values_match: bool = (
        planning_result.get("total_entradas") == float(expected_income)
        and planning_result.get("total_saidas") == float(expected_expenses)
        and planning_result.get("saldo_final") == float(expected_balance)
    )
    planning_route_match: bool = planning_result.get("intent") == "plan_current_month"
    results.append(
        BenchmarkResult(
            "TC-01",
            planning_route_match and planning_values_match,
            (
                f"planejamento de {last_closed_month}; entradas={expected_income:.2f}, "
                f"saidas={expected_expenses:.2f}, saldo={expected_balance:.2f}"
            ),
            (
                f"intent={planning_result.get('intent')}; "
                f"entradas={planning_result.get('total_entradas')}; "
                f"saidas={planning_result.get('total_saidas')}; "
                f"saldo={planning_result.get('saldo_final')}"
            ),
        )
    )

    coffee_records: List[Tuple[datetime, str, Decimal]] = []
    for transaction in transactions:
        for item in transaction.itens:
            if normalize_query(item.descricao).startswith("cafe torrado"):
                coffee_records.append(
                    (
                        transaction.data_emissao,
                        transaction.nota_id,
                        item.valor_unitario,
                    )
                )
    coffee_records.sort()
    if not coffee_records:
        raise ValueError("The dataset has no recurring coffee product records.")
    first_coffee_price: Decimal = coffee_records[0][2]
    last_coffee_price: Decimal = coffee_records[-1][2]
    expected_price_change: Decimal = abs(last_coffee_price - first_coffee_price)
    expected_price_change_percent: Decimal = (
        (last_coffee_price - first_coffee_price) / first_coffee_price * Decimal("100")
    )
    price_result = workflow.invoke(
        {
            "user_query": (
                "Quanto o preco unitario do Cafe Torrado 500g variou em reais "
                "e em porcentagem entre o primeiro e o ultimo registro?"
            ),
            "transactions": transactions,
        }
    )
    actual_price_change: Optional[float] = price_result.get("variacao_preco_reais")
    actual_price_change_percent: Optional[float] = price_result.get(
        "variacao_preco_percentual"
    )
    price_route_match: bool = price_result.get("intent") == "price_product"
    price_values_match: bool = (
        actual_price_change == float(expected_price_change)
        and actual_price_change_percent == float(expected_price_change_percent)
    )
    results.append(
        BenchmarkResult(
            "TC-02",
            price_route_match and price_values_match,
            (
                f"price_product; variacao=R${expected_price_change:.2f}; "
                f"percentual={expected_price_change_percent:.2f}%"
            ),
            (
                f"intent={price_result.get('intent')}; "
                f"variacao={actual_price_change}; "
                f"percentual={actual_price_change_percent}"
            ),
        )
    )

    registration_result = workflow.invoke(
        {
            "user_query": (
                "Registre este cupom: Mercado Central, 2x Leite Integral 1L "
                "a R$ 5,40 e 1x Arroz 5kg a R$ 27,90, pago no PIX."
            ),
            "transactions": transactions,
        }
    )
    registered_transaction: object = registration_result.get(
        "registered_transaction"
    )
    registration_total: Optional[float] = (
        registered_transaction.get("valor_total_nota")
        if isinstance(registered_transaction, dict)
        else None
    )
    registration_items: Optional[List[object]] = (
        registered_transaction.get("itens")
        if isinstance(registered_transaction, dict)
        else None
    )
    registration_passed: bool = (
        registration_result.get("intent") == "register"
        and registration_total == 38.70
        and registration_items is not None
        and len(registration_items) == 2
    )
    results.append(
        BenchmarkResult(
            "TC-03",
            registration_passed,
            "registro persistido com total=38.70 e dois itens",
            (
                f"intent={registration_result.get('intent')}; "
                f"registered_transaction={registered_transaction}; "
                f"transactions={len(registration_result.get('transactions', []))}"
            ),
        )
    )

    clarification_result = workflow.invoke(
        {"user_query": "Gastei 85 reais hoje."}
    )
    clarification: Optional[str] = clarification_result.get("assistant_response")
    clarification_text: str = normalize_query(clarification or "")
    asks_for_details: bool = all(
        detail in clarification_text
        for detail in ("item", "estabelecimento", "categoria")
    )
    clarification_passed: bool = (
        clarification_result.get("intent") == "register"
        and asks_for_details
        and "transactions" not in clarification_result
    )
    results.append(
        BenchmarkResult(
            "TC-04",
            clarification_passed,
            "pedido de item, estabelecimento e categoria; nenhuma gravacao",
            (
                f"guard_route={clarification_result.get('guard_route')}; "
                f"intent={clarification_result.get('intent')}; "
                f"assistant_response={clarification}"
            ),
        )
    )

    current_month: str = date.today().strftime("%Y-%m")
    monthly_category_expenses: Dict[str, Decimal] = {}
    for transaction in transactions:
        if (
            transaction.tipo_movimentacao == "saida"
            and transaction.data_emissao.strftime("%Y-%m") == current_month
            and transaction.categoria_principal
            in ("restaurantes_delivery", "entretenimento")
        ):
            monthly_category_expenses[transaction.categoria_principal] = (
                monthly_category_expenses.get(
                    transaction.categoria_principal, Decimal("0.00")
                )
                + transaction.valor_total_nota
            )
    expected_category_totals: Dict[str, float] = {
        category: float(amount.quantize(Decimal("0.01")))
        for category, amount in monthly_category_expenses.items()
    }
    expected_remaining_budget: float = float(
        (
            MONTHLY_RESTAURANTS_LIMIT
            - sum(monthly_category_expenses.values(), Decimal("0.00"))
        ).quantize(Decimal("0.01"))
    )
    reflection_result = workflow.invoke(
        {
            "user_query": (
                "Some meus gastos com delivery e entretenimento deste mes e me "
                "diga quanto falta para estourar a meta."
            ),
            "transactions": transactions,
        }
    )
    actual_category_totals: Optional[Dict[str, float]] = reflection_result.get(
        "category_totals"
    )
    actual_remaining_budget: Optional[float] = reflection_result.get(
        "remaining_budget"
    )
    actual_attempts: int = reflection_result.get("attempts", 0)
    reflection_passed: bool = (
        actual_attempts >= 1
        and actual_category_totals == expected_category_totals
        and actual_remaining_budget == expected_remaining_budget
    )
    results.append(
        BenchmarkResult(
            "TC-05",
            reflection_passed,
            (
                f"attempts>=1; totais={expected_category_totals}; "
                f"restante={expected_remaining_budget:.2f}"
            ),
            (
                f"attempts={actual_attempts}; totais={actual_category_totals}; "
                f"restante={actual_remaining_budget}; intent={reflection_result.get('intent')}"
            ),
        )
    )
    return results


def main() -> int:
    results: List[BenchmarkResult] = run_benchmarks()
    passed_count: int = sum(result.passed for result in results)
    for result in results:
        status: str = "PASS" if result.passed else "FAIL"
        print(
            f"{result.case_id} {status}\n"
            f"  expected: {result.expected}\n"
            f"  actual:   {result.actual}"
        )
    print(f"\nScore: {passed_count}/{len(results)}")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
