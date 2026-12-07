from typing import Optional

from langgraph.graph import END, START, StateGraph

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


def build_workflow():
    workflow = StateGraph(FinancialPlanningState)
    workflow.add_node("input_guard", apply_input_guard)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("financial_planning", perform_financial_planning)
    workflow.add_node("history_analysis", analyze_income_expense_history)
    workflow.add_node("guarded_response", respond_to_guarded_request)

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
    workflow.add_edge("financial_planning", END)
    workflow.add_edge("history_analysis", END)
    workflow.add_edge("guarded_response", END)
    return workflow.compile()
