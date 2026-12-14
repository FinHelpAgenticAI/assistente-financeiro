"""Arquitetura 1: workflow.

A topologia está no código: todo pedido percorre os mesmos passos. O modelo lê o
pedido junto com a conversa anterior e o classifica em um ou mais cálculos, já com
os filtros de cada ferramenta (with_structured_output); o código monta as chamadas
das ferramentas, as mesmas que os agentes usam, e o modelo redige a resposta, que
passa pelo ciclo de verificação comum às três arquiteturas. O modelo escolhe entre
caminhos previstos, sem criar caminhos nem repetir passos.

START -> input_guard -+-(bloqueado)-> guarded_response -> END
                      +-(ok)-> prepare -> classify_request -+-(fora de finanças)-> decline_request -> END
                                                            +-> build_tool_call -> tools -> generate_response
    generate_response -> verify_response -(aprovada)-> END
                         verify_response -(reprovada)-> discard_response -> generate_response
                         verify_response -(5 reprovações)-> verification_limit_reached -> END
"""

import json
from functools import partial
from typing import Dict, List, Literal, Optional, Sequence, Tuple
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.adapters.llm_adapter import LLMAdapter
from src.architectures.single_agent import prepare_conversation
from src.guardrails import GUARDED_RESPONSES, apply_input_guard, respond_to_guarded_request, route_after_guard
from src.prompts.templates import (
    COMBINED_RESPONSE_PROMPT,
    EXPENSE_QUERY_PROMPT,
    FINANCIAL_PLANNING_PROMPT,
    HISTORY_ANALYSIS_PROMPT,
    PRICE_VARIATION_PROMPT,
    REQUEST_CLASSIFICATION_PROMPT,
)
from src.schemas.models import NFE, FinancialIntent, FinancialPlanningState, FinancialRequest, RequestClassification, ToolRequest
from src.services.finance_tools import FINANCE_TOOLS, analyze_monthly_history, calculate_financial_plan, get_expenses, get_item_price_variation
from src.utils.messages import format_conversation
from src.verification import add_verification_cycle, get_turn_facts

# Limite de cálculos por pergunta, contra uma classificação que repita a mesma consulta
MAX_TOOL_REQUESTS = 4
DEFAULT_TOOL_REQUEST: ToolRequest = {"intent": "plan_current_month", "arguments": {}}

# Ferramenta de cada intenção e, para cada campo da classificação que ela usa, o argumento
# correspondente da ferramenta (em português, como o modelo vê nos agentes)
INTENT_TOOLS: Dict[FinancialIntent, Tuple[BaseTool, Dict[str, str]]] = {
    "plan_current_month": (calculate_financial_plan, {}),
    "analyze_history": (analyze_monthly_history, {}),
    "query_spending": (get_expenses, {"category": "categoria", "month": "mes", "establishment": "estabelecimento"}),
    "price_variation": (get_item_price_variation, {"item": "item"}),
}

# Intenção de cada ferramenta, para descrever com o mesmo vocabulário o que as três arquiteturas calcularam
TOOL_INTENTS: Dict[str, FinancialIntent] = {tool.name: intent for intent, (tool, _) in INTENT_TOOLS.items()}

# Prompt da resposta quando todos os cálculos são da mesma intenção; intenções diferentes usam COMBINED_RESPONSE_PROMPT
RESPONSE_PROMPTS: Dict[FinancialIntent, ChatPromptTemplate] = {
    "plan_current_month": FINANCIAL_PLANNING_PROMPT,
    "analyze_history": HISTORY_ANALYSIS_PROMPT,
    "query_spending": EXPENSE_QUERY_PROMPT,
    "price_variation": PRICE_VARIATION_PROMPT,
}


def get_transactions(state: FinancialPlanningState) -> Sequence[NFE]:
    transactions = state.get("transactions")
    if not transactions:
        raise ValueError("Ao menos uma transação financeira deve estar presente no estado para realização dos cálculos")
    return transactions


def get_user_query(state: FinancialPlanningState) -> str:
    user_query = state.get("user_query")
    if user_query is None:
        raise ValueError("O estado deve conter user_query.")
    return user_query


def get_tool_requests(state: FinancialPlanningState) -> List[ToolRequest]:
    tool_requests = state.get("tool_requests")
    if not tool_requests:
        raise ValueError("A classificação do pedido deve rodar antes das ferramentas e da resposta.")
    return tool_requests


# Classificação
def get_available_categories(transactions: Sequence[NFE]) -> List[str]:
    return sorted({transaction.categoria_principal for transaction in transactions if transaction.tipo_movimentacao == "saida"})


def get_available_months(transactions: Sequence[NFE]) -> List[str]:
    return sorted({transaction.data_emissao.strftime("%Y-%m") for transaction in transactions})


def build_tool_request(request: FinancialRequest, transactions: Sequence[NFE]) -> Optional[ToolRequest]:
    """Intenção e argumentos da ferramenta, descartando filtros que não existem nas notas.

    Variação de preço sem produto não tem o que consultar e é descartada.
    """
    if request.intent == "price_variation" and not request.item:
        return None
    valid_values = {"category": get_available_categories(transactions), "month": get_available_months(transactions)}
    _, argument_names = INTENT_TOOLS[request.intent]
    fields = {field: getattr(request, field) for field in argument_names if getattr(request, field)}
    valid_fields = {field: value for field, value in fields.items() if field not in valid_values or value in valid_values[field]}
    return {"intent": request.intent, "arguments": {argument_names[field]: value for field, value in valid_fields.items()}}


def build_tool_requests(classification: RequestClassification, transactions: Sequence[NFE]) -> List[ToolRequest]:
    """Um cálculo por pedido da classificação, sem repetições; sem nenhum válido, o planejamento."""
    tool_requests: List[ToolRequest] = []
    for request in classification.requests:
        tool_request = build_tool_request(request, transactions)
        if tool_request is not None and tool_request not in tool_requests:
            tool_requests.append(tool_request)
    return tool_requests[:MAX_TOOL_REQUESTS] or [DEFAULT_TOOL_REQUEST]


def classify_request(state: FinancialPlanningState, llm: LLMAdapter) -> FinancialPlanningState:
    """O modelo interpreta o pedido com a conversa anterior, diz se é de finanças e extrai os cálculos e filtros."""
    transactions = get_transactions(state)
    values = {
        "conversation": format_conversation(state.get("messages", [])),
        "user_query": get_user_query(state),
        "categories": ", ".join(get_available_categories(transactions)),
        "months": ", ".join(get_available_months(transactions)),
    }
    classification = llm.invoke_structured(REQUEST_CLASSIFICATION_PROMPT, values, RequestClassification)
    if not classification.related_to_finances:
        return {"guard_route": "off_topic", "tool_requests": []}
    return {"tool_requests": build_tool_requests(classification, transactions)}


def route_after_classification(state: FinancialPlanningState) -> Literal["off_topic", "in_scope"]:
    return "off_topic" if state.get("guard_route") == "off_topic" else "in_scope"


def decline_request(state: FinancialPlanningState) -> FinancialPlanningState:
    """Recusa o pedido que o modelo, lendo a conversa, não reconheceu como de finanças; a recusa fica na conversa."""
    response = GUARDED_RESPONSES["off_topic"]
    return {"assistant_response": response, "messages": [AIMessage(response)]}


def build_tool_call(state: FinancialPlanningState) -> FinancialPlanningState:
    """O código monta uma chamada por cálculo, na mesma mensagem; o ToolNode as executa como nos agentes."""
    tool_calls = [{"name": INTENT_TOOLS[request["intent"]][0].name, "args": request["arguments"], "id": f"workflow-{uuid4().hex}"} for request in get_tool_requests(state)]
    return {"messages": [AIMessage("", tool_calls=tool_calls)]}


# Resposta
def generate_financial_response(state: FinancialPlanningState, llm: LLMAdapter) -> FinancialPlanningState:
    """Redige a resposta com os fatos de todas as ferramentas da pergunta e a registra na conversa."""
    intents = {request["intent"] for request in get_tool_requests(state)}
    prompt = RESPONSE_PROMPTS[next(iter(intents))] if len(intents) == 1 else COMBINED_RESPONSE_PROMPT
    values = {
        "conversation": format_conversation(state.get("messages", [])),
        "user_query": get_user_query(state),
        "facts": json.dumps(get_turn_facts(state), ensure_ascii=False, default=str),
        "verification_feedback": state.get("verification_feedback", ""),
    }
    response = llm.invoke_prompt(prompt, values)
    return {"assistant_response": response, "messages": [AIMessage(response)]}


def build_workflow(adapter: Optional[LLMAdapter] = None, checkpointer=None):
    llm = adapter or LLMAdapter()
    graph = StateGraph(FinancialPlanningState)
    graph.add_node("input_guard", apply_input_guard)
    graph.add_node("guarded_response", respond_to_guarded_request)
    graph.add_node("prepare", prepare_conversation)
    graph.add_node("classify_request", partial(classify_request, llm=llm))
    graph.add_node("decline_request", decline_request)
    graph.add_node("build_tool_call", build_tool_call)
    graph.add_node("tools", ToolNode(FINANCE_TOOLS))
    graph.add_node("generate_response", partial(generate_financial_response, llm=llm))

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard", route_after_guard, {"in_scope": "prepare", "blocked_sensitive": "guarded_response", "off_topic": "guarded_response"}
    )
    graph.add_edge("prepare", "classify_request")
    graph.add_conditional_edges("classify_request", route_after_classification, {"in_scope": "build_tool_call", "off_topic": "decline_request"})
    graph.add_edge("build_tool_call", "tools")
    graph.add_edge("tools", "generate_response")
    add_verification_cycle(graph, llm, response_node="generate_response", retry_node="generate_response")
    graph.add_edge("decline_request", END)
    graph.add_edge("guarded_response", END)
    return graph.compile(checkpointer=checkpointer)
