import json
from typing import Optional

from langgraph.graph import END, START, StateGraph

from src.adapters.llm_adapter import LLMAdapter
from src.prompts.templates import (
    FINANCIAL_PLANNING_PROMPT,
    HISTORY_ANALYSIS_PROMPT,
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


def generate_financial_response(
    state: FinancialPlanningState,
    adapter: LLMAdapter,
) -> FinancialPlanningState:
    user_query: Optional[str] = state.get("user_query")
    intent: Optional[FinancialIntent] = state.get("intent")
    if user_query is None or intent is None:
        raise ValueError("Intent and user_query are required to generate a response.")

    if intent == "plan_current_month":
        planning_state: dict[str, object] = {
            "total_entradas": state["total_entradas"],
            "total_saidas": state["total_saidas"],
            "saldo_final": state["saldo_final"],
            "saldo_inicial_assumido": state["saldo_inicial_assumido"],
            "resumo_risco": state["resumo_risco"],
            "dicas_organizacao_financeira": state[
                "dicas_organizacao_financeira"
            ],
        }
        response: str = adapter.invoke_prompt(
            FINANCIAL_PLANNING_PROMPT,
            {
                "user_query": user_query,
                "planning_state": json.dumps(planning_state, ensure_ascii=False),
            },
        )
    elif intent == "analyze_history":
        history_state: dict[str, object] = {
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
        response = adapter.invoke_prompt(
            HISTORY_ANALYSIS_PROMPT,
            {
                "user_query": user_query,
                "history_state": json.dumps(history_state, ensure_ascii=False),
            },
        )
    else:
        raise ValueError(f"Unsupported response intent: {intent}")
    return {"assistant_response": response}


def build_workflow(adapter: Optional[LLMAdapter] = None):
    model_adapter: Optional[LLMAdapter] = adapter

    def generate_response_node(
        state: FinancialPlanningState,
    ) -> FinancialPlanningState:
        nonlocal model_adapter
        if model_adapter is None:
            model_adapter = LLMAdapter()
        return generate_financial_response(state, model_adapter)

    workflow = StateGraph(FinancialPlanningState)
    workflow.add_node("input_guard", apply_input_guard)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("financial_planning", perform_financial_planning)
    workflow.add_node("history_analysis", analyze_income_expense_history)
    workflow.add_node("guarded_response", respond_to_guarded_request)
    workflow.add_node("generate_response", generate_response_node)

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
    workflow.add_edge("generate_response", END)
    workflow.add_edge("guarded_response", END)
    return workflow.compile()
