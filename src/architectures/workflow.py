"""Arquitetura 1: workflow.

A topologia está no código: a intenção é classificada por palavras-chave e cada
intenção segue um caminho fixo. O modelo só redige a resposta e a verifica, num
ciclo de até cinco tentativas.

START -> input_guard -+-(bloqueado)-> guarded_response -> END
                      +-(ok)-> prepare -> classify_intent -+-> financial_planning -+
                                                           +-> history_analysis ---+
                                                                                   v
             END <-(aprovada)- verify_response <-> generate_response <-------------+
                               verify_response -(5 reprovações)-> verification_limit_reached -> END
"""

import json
from typing import Dict, Literal, Optional, Sequence, Set, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from src.adapters.llm_adapter import LLMAdapter
from src.data import load_transactions
from src.guardrails import (
    apply_input_guard,
    contains_keyword,
    normalize_query,
    respond_to_guarded_request,
    route_after_guard,
)
from src.prompts.templates import (
    FINANCIAL_PLANNING_PROMPT,
    HISTORY_ANALYSIS_PROMPT,
    RESPONSE_VERIFICATION_PROMPT,
)
from src.schemas.models import NFE, FinancialIntent, FinancialPlanningState
from src.services.finance import (
    analyze_income_expense_history,
    perform_financial_planning,
)

MAX_VERIFICATION_ATTEMPTS = 5

HISTORY_INTENT_KEYWORDS: Set[str] = {
    "historico", "historicos", "tendencia", "evolucao", "pico", "picos",
    "depressao", "entradas", "saidas", "consumo", "comparar", "comparacao",
    "ultimos meses", "meses anteriores", "ao longo do tempo", "preco", "precos",
}

# Fatos que cada intenção entrega ao modelo, e o prompt/variável que os recebe
RESPONSE_FACT_KEYS: Dict[FinancialIntent, Tuple[str, ...]] = {
    "plan_current_month": (
        "total_entradas", "total_saidas", "saldo_final", "saldo_inicial_assumido",
        "resumo_risco", "dicas_organizacao_financeira",
    ),
    "analyze_history": (
        "historico_entradas_mensais", "historico_saidas_mensais", "saldo_mensal",
        "mes_pico_gastos", "valor_pico_gastos", "mes_menor_gasto",
        "valor_menor_gasto", "meses_saidas_superam_entradas", "resumo_historico",
    ),
}
RESPONSE_PROMPTS: Dict[FinancialIntent, Tuple[ChatPromptTemplate, str]] = {
    "plan_current_month": (FINANCIAL_PLANNING_PROMPT, "planning_state"),
    "analyze_history": (HISTORY_ANALYSIS_PROMPT, "history_state"),
}

INVALID_JSON_FEEDBACK = (
    "A verificação não retornou JSON válido. Reescreva a resposta "
    "de forma direta, incluindo os fatos calculados."
)
INVALID_FIELDS_FEEDBACK = (
    "A verificação não retornou os campos satisfied (booleano) e "
    "feedback (texto). Reescreva a resposta incluindo os fatos calculados."
)
MISSING_FEEDBACK = (
    "A resposta ainda não atende completamente ao pedido. Responda "
    "diretamente à pergunta usando todos os fatos calculados relevantes."
)
VERIFICATION_LIMIT_RESPONSE = (
    "Não consegui confirmar que a resposta atende completamente ao seu "
    "pedido após cinco tentativas. Tente reformular a pergunta."
)


def get_transactions(state: FinancialPlanningState) -> Sequence[NFE]:
    transactions = state.get("transactions")
    if not transactions:
        raise ValueError("Ao menos uma transação financeira deve estar presente no estado para realização dos cálculos")
    return transactions


# Preparação e classificação
def prepare(state: FinancialPlanningState) -> FinancialPlanningState:
    """Carrega as notas, se não vieram na entrada, e zera o ciclo de verificação."""
    update: FinancialPlanningState = {
        "response_verified": False,
        "verification_attempts": 0,
        "verification_feedback": "",
    }
    if not state.get("transactions"):
        update["transactions"] = load_transactions()
    return update


def classify_intent(state: FinancialPlanningState) -> FinancialPlanningState:
    user_query = state.get("user_query")
    if user_query is None:
        raise ValueError("O estado deve conter user_query.")
    if contains_keyword(normalize_query(user_query), HISTORY_INTENT_KEYWORDS):
        return {"intent": "analyze_history"}
    return {"intent": "plan_current_month"}


def route_after_intent(state: FinancialPlanningState) -> FinancialIntent:
    intent = state.get("intent")
    if intent is None:
        raise ValueError("O classificador de intenção deve rodar antes do roteamento.")
    return intent


# Cálculos (as mesmas funções que os agentes recebem como ferramentas)
def financial_planning(state: FinancialPlanningState) -> FinancialPlanningState:
    return perform_financial_planning(get_transactions(state))


def history_analysis(state: FinancialPlanningState) -> FinancialPlanningState:
    return analyze_income_expense_history(get_transactions(state))


# Resposta e ciclo de verificação
def financial_response_facts(state: FinancialPlanningState) -> Dict[str, object]:
    intent = state.get("intent")
    keys = RESPONSE_FACT_KEYS.get(intent)
    if keys is None:
        raise ValueError(f"Intenção não suportada na geração da resposta: {intent}")
    return {key: state[key] for key in keys}


def generate_financial_response(
    state: FinancialPlanningState, adapter: LLMAdapter
) -> FinancialPlanningState:
    user_query = state.get("user_query")
    intent = state.get("intent")
    if user_query is None or intent is None:
        raise ValueError("intent e user_query são obrigatórios para gerar a resposta.")

    prompt, facts_variable = RESPONSE_PROMPTS[intent]
    response = adapter.invoke_prompt(
        prompt,
        {
            "user_query": user_query,
            "verification_feedback": state.get("verification_feedback", ""),
            facts_variable: json.dumps(financial_response_facts(state), ensure_ascii=False),
        },
    )
    return {"assistant_response": response}


def parse_verification(raw_verification: str) -> Tuple[bool, str]:
    """Interpreta o JSON do verificador; respostas inválidas contam como reprovação."""
    text = raw_verification.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip().removeprefix("json").strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return False, INVALID_JSON_FEEDBACK

    satisfied = result.get("satisfied") if isinstance(result, dict) else None
    feedback = result.get("feedback") if isinstance(result, dict) else None
    if not isinstance(satisfied, bool) or not isinstance(feedback, str):
        return False, INVALID_FIELDS_FEEDBACK
    feedback = feedback.strip()
    if not satisfied and not feedback:
        feedback = MISSING_FEEDBACK
    return satisfied, feedback


def verify_financial_response(
    state: FinancialPlanningState, adapter: LLMAdapter
) -> FinancialPlanningState:
    user_query = state.get("user_query")
    assistant_response = state.get("assistant_response")
    if user_query is None or assistant_response is None:
        raise ValueError("A pergunta do usuário e a resposta gerada são obrigatórias para a verificação.")

    raw_verification = adapter.invoke_prompt(
        RESPONSE_VERIFICATION_PROMPT,
        {
            "user_query": user_query,
            "answer_facts": json.dumps(financial_response_facts(state), ensure_ascii=False),
            "assistant_response": assistant_response,
        },
    )
    satisfied, feedback = parse_verification(raw_verification)
    return {
        "response_verified": satisfied,
        "verification_attempts": state.get("verification_attempts", 0) + 1,
        "verification_feedback": feedback,
    }


def route_after_verification(
    state: FinancialPlanningState,
) -> Literal["verified", "retry", "exhausted"]:
    if state.get("response_verified", False):
        return "verified"
    if state.get("verification_attempts", 0) < MAX_VERIFICATION_ATTEMPTS:
        return "retry"
    return "exhausted"


def respond_after_verification_limit(
    state: FinancialPlanningState,
) -> FinancialPlanningState:
    if state.get("verification_attempts") != MAX_VERIFICATION_ATTEMPTS:
        raise ValueError("A resposta de limite de verificação exige cinco tentativas.")
    return {"assistant_response": VERIFICATION_LIMIT_RESPONSE}


def build_workflow(adapter: Optional[LLMAdapter] = None):
    model_adapter = adapter

    def get_model_adapter() -> LLMAdapter:
        nonlocal model_adapter
        if model_adapter is None:
            model_adapter = LLMAdapter()
        return model_adapter

    def generate_response(state: FinancialPlanningState) -> FinancialPlanningState:
        return generate_financial_response(state, get_model_adapter())

    def verify_response(state: FinancialPlanningState) -> FinancialPlanningState:
        return verify_financial_response(state, get_model_adapter())

    graph = StateGraph(FinancialPlanningState)
    graph.add_node("input_guard", apply_input_guard)
    graph.add_node("guarded_response", respond_to_guarded_request)
    graph.add_node("prepare", prepare)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("financial_planning", financial_planning)
    graph.add_node("history_analysis", history_analysis)
    graph.add_node("generate_response", generate_response)
    graph.add_node("verify_response", verify_response)
    graph.add_node("verification_limit_reached", respond_after_verification_limit)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        route_after_guard,
        {
            "in_scope": "prepare",
            "blocked_sensitive": "guarded_response",
            "off_topic": "guarded_response",
        },
    )
    graph.add_edge("prepare", "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "plan_current_month": "financial_planning",
            "analyze_history": "history_analysis",
        },
    )
    graph.add_edge("financial_planning", "generate_response")
    graph.add_edge("history_analysis", "generate_response")
    graph.add_edge("generate_response", "verify_response")
    graph.add_conditional_edges(
        "verify_response",
        route_after_verification,
        {
            "verified": END,
            "retry": "generate_response",
            "exhausted": "verification_limit_reached",
        },
    )
    graph.add_edge("verification_limit_reached", END)
    graph.add_edge("guarded_response", END)
    return graph.compile()
