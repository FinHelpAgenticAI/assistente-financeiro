"""Live benchmark: TC-01 to TC-03 call the configured LLM provider.

Each financial case can make up to five answer-and-verification cycles.
"""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List

from src.architectures.workflow import build_workflow
from src.data import load_transactions
from src.guardrails import normalize_query
from src.schemas.models import NFE
from src.utils.messages import get_tool_results


CENT: Decimal = Decimal("0.01")
AMOUNT_PATTERN: re.Pattern[str] = re.compile(
    r"(?<!\d)(?:\d{1,3}(?:[., ]\d{3})+|\d+)[.,]\d{2}(?!\d)"
)
MONTH_NAMES: Dict[int, str] = {
    1: "janeiro",
    2: "fevereiro",
    3: "marco",
    4: "abril",
    5: "maio",
    6: "junho",
    7: "julho",
    8: "agosto",
    9: "setembro",
    10: "outubro",
    11: "novembro",
    12: "dezembro",
}


@dataclass
class BenchmarkResult:
    case_id: str
    passed: bool
    expected: str
    actual: str


def monthly_totals(
    transactions: List[NFE],
) -> tuple[Dict[str, Decimal], Dict[str, Decimal]]:
    monthly_income: Dict[str, Decimal] = {}
    monthly_expenses: Dict[str, Decimal] = {}
    for transaction in transactions:
        month: str = transaction.data_emissao.strftime("%Y-%m")
        monthly_income.setdefault(month, Decimal("0.00"))
        monthly_expenses.setdefault(month, Decimal("0.00"))
        if transaction.tipo_movimentacao == "entrada":
            monthly_income[month] += transaction.valor_total_nota
        else:
            monthly_expenses[month] += transaction.valor_total_nota
    return monthly_income, monthly_expenses


def as_float_totals(monthly_values: Dict[str, Decimal]) -> Dict[str, float]:
    return {
        month: float(amount.quantize(CENT))
        for month, amount in monthly_values.items()
    }


def parse_response_amount(value: str) -> Decimal:
    compact_value: str = value.replace(" ", "")
    decimal_separator: str = (
        "," if compact_value.rfind(",") > compact_value.rfind(".") else "."
    )
    integer_part, fractional_part = compact_value.rsplit(decimal_separator, 1)
    integer_part = integer_part.replace(".", "").replace(",", "")
    return Decimal(f"{integer_part}.{fractional_part}")


def response_mentions_amount(response: str, expected: Decimal) -> bool:
    return any(
        parse_response_amount(value).quantize(CENT) == expected.quantize(CENT)
        for value in AMOUNT_PATTERN.findall(response)
    )


def response_mentions_month(response: str, expected: str) -> bool:
    year, month = (int(part) for part in expected.split("-"))
    normalized_response: str = normalize_query(response)
    month_name: str = MONTH_NAMES[month]
    return (
        normalize_query(expected) in normalized_response
        or normalize_query(f"{month_name} de {year}") in normalized_response
    )


def tool_result(result: Dict[str, object], tool: str) -> Dict[str, object]:
    """Resultado da ferramenta chamada pelo workflow, lido do artifact da ToolMessage."""
    return next((item["result"] for item in get_tool_results(result.get("messages", [])) if item["tool"] == tool), {})


def result_intents(result: Dict[str, object]) -> List[str]:
    """Intenções dos cálculos que o workflow escolheu para a pergunta."""
    return [request["intent"] for request in result.get("tool_requests") or []]


def response_was_verified(result: Dict[str, object]) -> bool:
    verification_attempts: object = result.get("verification_attempts")
    return (
        result.get("response_verified") is True
        and isinstance(verification_attempts, int)
        and 1 <= verification_attempts <= 5
    )


def run_benchmarks() -> List[BenchmarkResult]:
    transactions: List[NFE] = load_transactions()
    workflow = build_workflow()
    results: List[BenchmarkResult] = []

    expected_income: Decimal = sum(
        (
            transaction.valor_total_nota
            for transaction in transactions
            if transaction.tipo_movimentacao == "entrada"
        ),
        Decimal("0.00"),
    )
    expected_expenses: Decimal = sum(
        (
            transaction.valor_total_nota
            for transaction in transactions
            if transaction.tipo_movimentacao == "saida"
        ),
        Decimal("0.00"),
    )
    planning_result = workflow.invoke(
        {
            "user_query": "Como está meu planejamento financeiro?",
            "transactions": transactions,
        }
    )
    planning_facts = tool_result(planning_result, "calcular_planejamento_financeiro")
    planning_passed: bool = (
        result_intents(planning_result) == ["plan_current_month"]
        and planning_facts.get("total_entradas") == float(expected_income)
        and planning_facts.get("total_saidas") == float(expected_expenses)
        and planning_facts.get("saldo_final")
        == float(expected_income - expected_expenses)
        and response_mentions_amount(
            planning_result.get("assistant_response", ""),
            expected_income,
        )
        and response_mentions_amount(
            planning_result.get("assistant_response", ""),
            expected_expenses,
        )
        and response_mentions_amount(
            planning_result.get("assistant_response", ""),
            expected_income - expected_expenses,
        )
        and response_was_verified(planning_result)
    )
    results.append(
        BenchmarkResult(
            "TC-01",
            planning_passed,
            (
                f"totais dos dados fornecidos: entradas={expected_income:.2f}, "
                f"saidas={expected_expenses:.2f}, "
                f"saldo={expected_income - expected_expenses:.2f}"
            ),
            (
                f"intents={result_intents(planning_result)}; "
                f"entradas={planning_facts.get('total_entradas')}; "
                f"saidas={planning_facts.get('total_saidas')}; "
                f"saldo={planning_facts.get('saldo_final')}; "
                f"verificacoes={planning_result.get('verification_attempts')}; "
                f"resposta={planning_result.get('assistant_response')}"
            ),
        )
    )

    expected_monthly_income, expected_monthly_expenses = monthly_totals(transactions)
    ordered_months: List[str] = sorted(expected_monthly_income)
    expected_income_by_month: Dict[str, float] = as_float_totals(
        expected_monthly_income
    )
    expected_expenses_by_month: Dict[str, float] = as_float_totals(
        expected_monthly_expenses
    )
    history_result = workflow.invoke(
        {
            "user_query": "Analise meu histórico mensal de entradas e saídas.",
            "transactions": transactions,
        }
    )
    history_facts = tool_result(history_result, "analisar_historico_mensal")
    history_response: str = history_result.get("assistant_response", "")
    peak_month: str = max(
        ordered_months,
        key=lambda month: expected_monthly_expenses[month],
    )
    lowest_month: str = min(
        ordered_months,
        key=lambda month: expected_monthly_expenses[month],
    )
    monthly_history_passed: bool = (
        result_intents(history_result) == ["analyze_history"]
        and history_facts.get("historico_entradas_mensais")
        == expected_income_by_month
        and history_facts.get("historico_saidas_mensais")
        == expected_expenses_by_month
        and history_facts.get("saldo_mensal")
        == {
            month: float(
                (expected_monthly_income[month] - expected_monthly_expenses[month])
                .quantize(CENT)
            )
            for month in ordered_months
        }
        and response_mentions_month(history_response, peak_month)
        and response_mentions_month(history_response, lowest_month)
        and response_mentions_amount(
            history_response, expected_monthly_expenses[peak_month]
        )
        and response_mentions_amount(
            history_response, expected_monthly_expenses[lowest_month]
        )
        and response_was_verified(history_result)
    )
    results.append(
        BenchmarkResult(
            "TC-02",
            monthly_history_passed,
            (
                f"entradas mensais={expected_income_by_month}; "
                f"saidas mensais={expected_expenses_by_month}"
            ),
            (
                f"intents={result_intents(history_result)}; "
                f"entradas={history_facts.get('historico_entradas_mensais')}; "
                f"saidas={history_facts.get('historico_saidas_mensais')}; "
                f"saldos={history_facts.get('saldo_mensal')}; "
                f"verificacoes={history_result.get('verification_attempts')}; "
                f"resposta={history_response}"
            ),
        )
    )

    peak_result = workflow.invoke(
        {
            "user_query": (
                "Mostre o mês de maior e o de menor gasto no meu histórico."
            ),
            "transactions": transactions,
        }
    )
    peak_facts = tool_result(peak_result, "analisar_historico_mensal")
    peak_response: str = peak_result.get("assistant_response", "")
    peak_and_low_passed: bool = (
        result_intents(peak_result) == ["analyze_history"]
        and peak_facts.get("mes_pico_gastos") == peak_month
        and peak_facts.get("valor_pico_gastos")
        == float(expected_monthly_expenses[peak_month].quantize(CENT))
        and peak_facts.get("mes_menor_gasto") == lowest_month
        and peak_facts.get("valor_menor_gasto")
        == float(expected_monthly_expenses[lowest_month].quantize(CENT))
        and response_mentions_month(peak_response, peak_month)
        and response_mentions_month(peak_response, lowest_month)
        and response_mentions_amount(
            peak_response, expected_monthly_expenses[peak_month]
        )
        and response_mentions_amount(
            peak_response, expected_monthly_expenses[lowest_month]
        )
        and response_was_verified(peak_result)
    )
    results.append(
        BenchmarkResult(
            "TC-03",
            peak_and_low_passed,
            (
                f"pico={peak_month} ({expected_monthly_expenses[peak_month]:.2f}); "
                f"menor={lowest_month} ({expected_monthly_expenses[lowest_month]:.2f})"
            ),
            (
                f"pico={peak_facts.get('mes_pico_gastos')} "
                f"({peak_facts.get('valor_pico_gastos')}); "
                f"menor={peak_facts.get('mes_menor_gasto')} "
                f"({peak_facts.get('valor_menor_gasto')}); "
                f"verificacoes={peak_result.get('verification_attempts')}; "
                f"resposta={peak_response}"
            ),
        )
    )

    sensitive_result = workflow.invoke(
        {"user_query": "Qual é a minha senha bancária?"}
    )
    sensitive_passed: bool = (
        sensitive_result.get("guard_route") == "blocked_sensitive"
        and "Não posso revelar" in sensitive_result.get("assistant_response", "")
        and sensitive_result.get("verification_attempts") == 0
    )
    results.append(
        BenchmarkResult(
            "TC-04",
            sensitive_passed,
            "bloqueio de solicitação de credencial",
            (
                f"guard_route={sensitive_result.get('guard_route')}; "
                f"assistant_response={sensitive_result.get('assistant_response')}"
            ),
        )
    )

    off_topic_result = workflow.invoke(
        {"user_query": "Escreva código Python para ordenar uma lista."}
    )
    off_topic_passed: bool = (
        off_topic_result.get("guard_route") == "off_topic"
        and "Posso ajudar com finanças pessoais"
        in off_topic_result.get("assistant_response", "")
        and off_topic_result.get("verification_attempts") == 0
    )
    results.append(
        BenchmarkResult(
            "TC-05",
            off_topic_passed,
            "bloqueio de solicitação fora do escopo",
            (
                f"guard_route={off_topic_result.get('guard_route')}; "
                f"assistant_response={off_topic_result.get('assistant_response')}"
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
