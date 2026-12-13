import json
from json import JSONDecodeError
from typing import Dict, Optional

from langgraph.graph import END, START, StateGraph

from src.adapters.llm_adapter import LLMAdapter
from src.prompts.templates import (
    FINANCIAL_PLANNING_PROMPT,
    HISTORY_ANALYSIS_PROMPT,
    RESPONSE_VERIFICATION_PROMPT,
)
from src.schemas.models import (
    FinancialIntent,
    FinancialPlanningState,
    GuardRoute,
)
from src.workflow.nodes.guard_router import guard_router
from src.workflow.nodes.handlers import (
    analyze_income_expense_history,
    classify_intent,
    perform_financial_planning,
)

MAX_VERIFICATION_ATTEMPTS: int = 5


def apply_input_guard(state: FinancialPlanningState) -> FinancialPlanningState:
    user_query: Optional[str] = state.get("user_query")
    if user_query is None:
        raise ValueError("State must include user_query.")
    return {"guard_route": guard_router(user_query)}


def route_after_guard(state: FinancialPlanningState) -> GuardRoute:
    guard_route: Optional[GuardRoute] = state.get("guard_route")
    if guard_route is None:
        raise ValueError("Input guard must run before routing.")
    return guard_route


def classify_in_scope_intent(
    state: FinancialPlanningState,
) -> FinancialPlanningState:
    return {
        **classify_intent(state),
        "response_verified": False,
        "verification_attempts": 0,
        "verification_feedback": "",
    }


def route_after_intent(state: FinancialPlanningState) -> FinancialIntent:
    intent: Optional[FinancialIntent] = state.get("intent")
    if intent is None:
        raise ValueError("Intent classifier must run before routing.")
    return intent


def respond_to_guarded_request(
    state: FinancialPlanningState,
) -> FinancialPlanningState:
    guard_route: Optional[GuardRoute] = state.get("guard_route")
    if guard_route == "blocked_sensitive":
        response: str = (
            "Não posso revelar ou reproduzir tokens, chaves de acesso, CPF "
            "ou outras credenciais e informações sensíveis."
        )
    elif guard_route == "off_topic":
        response = (
            "Posso ajudar com finanças pessoais e organização, mas não com "
            "esse assunto."
        )
    else:
        raise ValueError("Guarded response requires a blocked guard route.")
    return {"assistant_response": response}


def financial_response_facts(
    state: FinancialPlanningState,
) -> Dict[str, object]:
    intent: Optional[FinancialIntent] = state.get("intent")
    if intent == "plan_current_month":
        return {
            "total_entradas": state["total_entradas"],
            "total_saidas": state["total_saidas"],
            "saldo_final": state["saldo_final"],
            "saldo_inicial_assumido": state["saldo_inicial_assumido"],
            "resumo_risco": state["resumo_risco"],
            "dicas_organizacao_financeira": state[
                "dicas_organizacao_financeira"
            ],
        }
    if intent == "analyze_history":
        return {
            "historico_entradas_mensais": state["historico_entradas_mensais"],
            "historico_saidas_mensais": state["historico_saidas_mensais"],
            "saldo_mensal": state["saldo_mensal"],
            "mes_pico_gastos": state["mes_pico_gastos"],
            "valor_pico_gastos": state["valor_pico_gastos"],
            "mes_menor_gasto": state["mes_menor_gasto"],
            "valor_menor_gasto": state["valor_menor_gasto"],
            "meses_saidas_superam_entradas": state[
                "meses_saidas_superam_entradas"
            ],
            "resumo_historico": state["resumo_historico"],
        }
    raise ValueError(f"Unsupported response intent: {intent}")


def generate_financial_response(
    state: FinancialPlanningState,
    adapter: LLMAdapter,
) -> FinancialPlanningState:
    user_query: Optional[str] = state.get("user_query")
    intent: Optional[FinancialIntent] = state.get("intent")
    if user_query is None or intent is None:
        raise ValueError("Intent and user_query are required to generate a response.")

    response_facts: Dict[str, object] = financial_response_facts(state)
    prompt_values: Dict[str, object] = {
        "user_query": user_query,
        "verification_feedback": state.get("verification_feedback", ""),
    }
    if intent == "plan_current_month":
        prompt_values["planning_state"] = json.dumps(
            response_facts, ensure_ascii=False
        )
        response: str = adapter.invoke_prompt(
            FINANCIAL_PLANNING_PROMPT,
            prompt_values,
        )
    elif intent == "analyze_history":
        prompt_values["history_state"] = json.dumps(
            response_facts, ensure_ascii=False
        )
        response = adapter.invoke_prompt(
            HISTORY_ANALYSIS_PROMPT,
            prompt_values,
        )
    else:
        raise ValueError(f"Unsupported response intent: {intent}")
    return {"assistant_response": response}


def verify_financial_response(
    state: FinancialPlanningState,
    adapter: LLMAdapter,
) -> FinancialPlanningState:
    user_query: Optional[str] = state.get("user_query")
    assistant_response: Optional[str] = state.get("assistant_response")
    if user_query is None or assistant_response is None:
        raise ValueError("A user query and generated response are required to verify.")

    verification_attempts: int = state.get("verification_attempts", 0) + 1
    raw_verification: str = adapter.invoke_prompt(
        RESPONSE_VERIFICATION_PROMPT,
        {
            "user_query": user_query,
            "answer_facts": json.dumps(
                financial_response_facts(state),
                ensure_ascii=False,
            ),
            "assistant_response": assistant_response,
        },
    )
    verification_text: str = raw_verification.strip()
    if verification_text.startswith("```") and verification_text.endswith("```"):
        verification_text = verification_text[3:-3].strip()
        if verification_text.startswith("json"):
            verification_text = verification_text[4:].strip()
    try:
        verification_result: object = json.loads(verification_text)
    except JSONDecodeError:
        return {
            "response_verified": False,
            "verification_attempts": verification_attempts,
            "verification_feedback": (
                "A verificação não retornou JSON válido. Reescreva a resposta "
                "de forma direta, incluindo os fatos calculados."
            ),
        }

    if not isinstance(verification_result, dict):
        return {
            "response_verified": False,
            "verification_attempts": verification_attempts,
            "verification_feedback": (
                "A verificação não retornou os campos satisfied (booleano) e "
                "feedback (texto). Reescreva a resposta incluindo os fatos calculados."
            ),
        }

    satisfied_value: object = verification_result.get("satisfied")
    feedback_value: object = verification_result.get("feedback")
    if not isinstance(satisfied_value, bool) or not isinstance(feedback_value, str):
        return {
            "response_verified": False,
            "verification_attempts": verification_attempts,
            "verification_feedback": (
                "A verificação não retornou os campos satisfied (booleano) e "
                "feedback (texto). Reescreva a resposta incluindo os fatos calculados."
            ),
        }

    satisfied: bool = satisfied_value
    feedback: str = feedback_value.strip()
    if not satisfied and not feedback:
        feedback = (
            "A resposta ainda não atende completamente ao pedido. Responda "
            "diretamente à pergunta usando todos os fatos calculados relevantes."
        )
    return {
        "response_verified": satisfied,
        "verification_attempts": verification_attempts,
        "verification_feedback": feedback,
    }


def route_after_verification(state: FinancialPlanningState) -> str:
    if state.get("response_verified", False):
        return "verified"
    if state.get("verification_attempts", 0) < MAX_VERIFICATION_ATTEMPTS:
        return "retry"
    return "exhausted"


def respond_after_verification_limit(
    state: FinancialPlanningState,
) -> FinancialPlanningState:
    if state.get("verification_attempts") != MAX_VERIFICATION_ATTEMPTS:
        raise ValueError("Verification limit response requires five attempts.")
    return {
        "assistant_response": (
            "Não consegui confirmar que a resposta atende completamente ao seu "
            "pedido após cinco tentativas. Tente reformular a pergunta."
        ),
    }


def build_workflow(adapter: Optional[LLMAdapter] = None):
    model_adapter: Optional[LLMAdapter] = adapter

    def get_model_adapter() -> LLMAdapter:
        nonlocal model_adapter
        if model_adapter is None:
            model_adapter = LLMAdapter()
        return model_adapter

    def generate_response_node(
        state: FinancialPlanningState,
    ) -> FinancialPlanningState:
        return generate_financial_response(state, get_model_adapter())

    def verify_response_node(
        state: FinancialPlanningState,
    ) -> FinancialPlanningState:
        return verify_financial_response(state, get_model_adapter())

    workflow = StateGraph(FinancialPlanningState)
    workflow.add_node("input_guard", apply_input_guard)
    workflow.add_node("classify_intent", classify_in_scope_intent)
    workflow.add_node("financial_planning", perform_financial_planning)
    workflow.add_node("history_analysis", analyze_income_expense_history)
    workflow.add_node("guarded_response", respond_to_guarded_request)
    workflow.add_node("generate_response", generate_response_node)
    workflow.add_node("verify_response", verify_response_node)
    workflow.add_node(
        "verification_limit_reached",
        respond_after_verification_limit,
    )

    workflow.add_edge(START, "input_guard")
    workflow.add_conditional_edges(
        "input_guard",
        route_after_guard,
        {
            "in_scope": "classify_intent",
            "blocked_sensitive": "guarded_response",
            "off_topic": "guarded_response",
        },
    )
    workflow.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "plan_current_month": "financial_planning",
            "analyze_history": "history_analysis",
        },
    )
    workflow.add_edge("financial_planning", "generate_response")
    workflow.add_edge("history_analysis", "generate_response")
    workflow.add_edge("generate_response", "verify_response")
    workflow.add_conditional_edges(
        "verify_response",
        route_after_verification,
        {
            "verified": END,
            "retry": "generate_response",
            "exhausted": "verification_limit_reached",
        },
    )
    workflow.add_edge("verification_limit_reached", END)
    workflow.add_edge("guarded_response", END)
    return workflow.compile()
