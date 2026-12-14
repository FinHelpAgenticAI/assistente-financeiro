"""Arquitetura 1: workflow.

A topologia está no código: todo pedido percorre os mesmos passos. O modelo
classifica o pedido em uma das quatro intenções, já com os filtros da ferramenta
(with_structured_output); o código monta a chamada da ferramenta da intenção, a
mesma que os agentes usam, e o modelo redige a resposta e a verifica, num ciclo
de até cinco tentativas. O modelo escolhe entre caminhos previstos, sem criar
caminhos nem repetir passos.

START -> input_guard -+-(bloqueado)-> guarded_response -> END
                      +-(ok)-> prepare -> classify_request -> build_tool_call -> tools -> generate_response
    generate_response <-> verify_response -(aprovada)-> record_response -> END
                          verify_response -(5 reprovações)-> verification_limit_reached -> record_response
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
from src.guardrails import apply_input_guard, respond_to_guarded_request, route_after_guard
from src.prompts.templates import (
    EXPENSE_QUERY_PROMPT,
    FINANCIAL_PLANNING_PROMPT,
    HISTORY_ANALYSIS_PROMPT,
    PRICE_VARIATION_PROMPT,
    REQUEST_CLASSIFICATION_PROMPT,
    RESPONSE_VERIFICATION_PROMPT,
)
from src.schemas.models import NFE, FinancialIntent, FinancialPlanningState, FinancialRequest
from src.services.finance_tools import FINANCE_TOOLS, analyze_monthly_history, calculate_financial_plan, get_expenses, get_item_price_variation
from src.utils.messages import get_tool_results

MAX_VERIFICATION_ATTEMPTS = 5

# Ferramenta de cada intenção e, para cada campo da classificação que ela usa, o argumento
# correspondente da ferramenta (em português, como o modelo vê nos agentes)
INTENT_TOOLS: Dict[FinancialIntent, Tuple[BaseTool, Dict[str, str]]] = {
    "plan_current_month": (calculate_financial_plan, {}),
    "analyze_history": (analyze_monthly_history, {}),
    "query_spending": (get_expenses, {"category": "categoria", "month": "mes", "establishment": "estabelecimento"}),
    "price_variation": (get_item_price_variation, {"item": "item"}),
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
    "query_spending": (
        "filtros", "quantidade_notas", "total_gasto", "gasto_por_categoria",
        "maiores_notas", "categorias_disponiveis",
    ),
    "price_variation": (
        "item", "encontrado", "compras", "primeiro_preco", "ultimo_preco",
        "menor_preco", "maior_preco", "variacao_percentual", "itens_disponiveis",
    ),
}
RESPONSE_PROMPTS: Dict[FinancialIntent, Tuple[ChatPromptTemplate, str]] = {
    "plan_current_month": (FINANCIAL_PLANNING_PROMPT, "planning_state"),
    "analyze_history": (HISTORY_ANALYSIS_PROMPT, "history_state"),
    "query_spending": (EXPENSE_QUERY_PROMPT, "expense_query"),
    "price_variation": (PRICE_VARIATION_PROMPT, "price_variation"),
}

INVALID_JSON_FEEDBACK = "A verificação não retornou JSON válido. Reescreva a resposta de forma direta, incluindo os fatos calculados."
INVALID_FIELDS_FEEDBACK = (
    "A verificação não retornou os campos satisfied (booleano) e feedback (texto). Reescreva a resposta incluindo os fatos calculados."
)
MISSING_FEEDBACK = (
    "A resposta ainda não atende completamente ao pedido. Responda diretamente à pergunta usando todos os fatos calculados relevantes."
)
VERIFICATION_LIMIT_RESPONSE = (
    "Não consegui confirmar que a resposta atende completamente ao seu pedido após cinco tentativas. Tente reformular a pergunta."
)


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


# Preparação e classificação
def prepare_turn(state: FinancialPlanningState) -> FinancialPlanningState:
    """Abre a pergunta na conversa e carrega as notas, como nos agentes, e zera o ciclo de verificação."""
    return {**prepare_conversation(state), "response_verified": False, "verification_attempts": 0, "verification_feedback": ""}


def get_available_categories(transactions: Sequence[NFE]) -> List[str]:
    return sorted({transaction.categoria_principal for transaction in transactions if transaction.tipo_movimentacao == "saida"})


def get_available_months(transactions: Sequence[NFE]) -> List[str]:
    return sorted({transaction.data_emissao.strftime("%Y-%m") for transaction in transactions})


def build_tool_arguments(request: FinancialRequest, transactions: Sequence[NFE]) -> Tuple[FinancialIntent, Dict[str, str]]:
    """Intenção e argumentos da ferramenta, descartando filtros que não existem nas notas.

    Variação de preço sem produto citado não tem o que consultar, e vira planejamento.
    """
    if request.intent == "price_variation" and not request.item:
        return "plan_current_month", {}
    valid_values = {"category": get_available_categories(transactions), "month": get_available_months(transactions)}
    _, argument_names = INTENT_TOOLS[request.intent]
    fields = {field: getattr(request, field) for field in argument_names if getattr(request, field)}
    valid_fields = {field: value for field, value in fields.items() if field not in valid_values or value in valid_values[field]}
    return request.intent, {argument_names[field]: value for field, value in valid_fields.items()}


def classify_request(state: FinancialPlanningState, llm: LLMAdapter) -> FinancialPlanningState:
    """O modelo classifica o pedido e extrai os filtros; o caminho seguinte é sempre o mesmo."""
    transactions = get_transactions(state)
    values = {"user_query": get_user_query(state), "categories": ", ".join(get_available_categories(transactions)), "months": ", ".join(get_available_months(transactions))}
    request = llm.invoke_structured(REQUEST_CLASSIFICATION_PROMPT, values, FinancialRequest)
    intent, arguments = build_tool_arguments(request, transactions)
    return {"intent": intent, "tool_arguments": arguments}


def build_tool_call(state: FinancialPlanningState) -> FinancialPlanningState:
    """O código monta a chamada da ferramenta da intenção; o ToolNode a executa como nos agentes."""
    intent = state.get("intent")
    if intent is None:
        raise ValueError("A classificação do pedido deve rodar antes da chamada da ferramenta.")
    tool, _ = INTENT_TOOLS[intent]
    tool_call = {"name": tool.name, "args": state.get("tool_arguments", {}), "id": f"workflow-{uuid4().hex}"}
    return {"messages": [AIMessage("", tool_calls=[tool_call])]}


# Resposta e ciclo de verificação
def get_response_facts(state: FinancialPlanningState) -> Dict[str, object]:
    """Fatos da ferramenta chamada nesta pergunta, filtrados pelas chaves que a intenção entrega ao modelo."""
    intent = state.get("intent")
    keys = RESPONSE_FACT_KEYS.get(intent)
    if keys is None:
        raise ValueError(f"Intenção não suportada na geração da resposta: {intent}")
    results = get_tool_results(state.get("messages", []))
    if not results:
        raise ValueError("A ferramenta da intenção deve rodar antes da geração da resposta.")
    result = results[-1]["result"]
    return {key: result[key] for key in keys if key in result}


def generate_financial_response(state: FinancialPlanningState, llm: LLMAdapter) -> FinancialPlanningState:
    user_query = state.get("user_query")
    intent = state.get("intent")
    if user_query is None or intent is None:
        raise ValueError("intent e user_query são obrigatórios para gerar a resposta.")

    prompt, facts_variable = RESPONSE_PROMPTS[intent]
    facts = json.dumps(get_response_facts(state), ensure_ascii=False)
    response = llm.invoke_prompt(prompt, {"user_query": user_query, "verification_feedback": state.get("verification_feedback", ""), facts_variable: facts})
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


def verify_financial_response(state: FinancialPlanningState, llm: LLMAdapter) -> FinancialPlanningState:
    user_query = state.get("user_query")
    assistant_response = state.get("assistant_response")
    if user_query is None or assistant_response is None:
        raise ValueError("A pergunta do usuário e a resposta gerada são obrigatórias para a verificação.")

    raw_verification = llm.invoke_prompt(
        RESPONSE_VERIFICATION_PROMPT,
        {
            "user_query": user_query,
            "answer_facts": json.dumps(get_response_facts(state), ensure_ascii=False),
            "assistant_response": assistant_response,
        },
    )
    satisfied, feedback = parse_verification(raw_verification)
    return {
        "response_verified": satisfied,
        "verification_attempts": state.get("verification_attempts", 0) + 1,
        "verification_feedback": feedback,
    }


def route_after_verification(state: FinancialPlanningState) -> Literal["verified", "retry", "exhausted"]:
    if state.get("response_verified", False):
        return "verified"
    if state.get("verification_attempts", 0) < MAX_VERIFICATION_ATTEMPTS:
        return "retry"
    return "exhausted"


def respond_after_verification_limit(state: FinancialPlanningState) -> FinancialPlanningState:
    if state.get("verification_attempts") != MAX_VERIFICATION_ATTEMPTS:
        raise ValueError("A resposta de limite de verificação exige cinco tentativas.")
    return {"assistant_response": VERIFICATION_LIMIT_RESPONSE}


def record_response(state: FinancialPlanningState) -> FinancialPlanningState:
    """Registra a resposta final na conversa, como fazem os agentes, para que o checkpointer guarde o histórico completo."""
    return {"messages": [AIMessage(state["assistant_response"])]}


def build_workflow(adapter: Optional[LLMAdapter] = None, checkpointer=None):
    llm = adapter or LLMAdapter()
    graph = StateGraph(FinancialPlanningState)
    graph.add_node("input_guard", apply_input_guard)
    graph.add_node("guarded_response", respond_to_guarded_request)
    graph.add_node("prepare", prepare_turn)
    graph.add_node("classify_request", partial(classify_request, llm=llm))
    graph.add_node("build_tool_call", build_tool_call)
    graph.add_node("tools", ToolNode(FINANCE_TOOLS))
    graph.add_node("generate_response", partial(generate_financial_response, llm=llm))
    graph.add_node("verify_response", partial(verify_financial_response, llm=llm))
    graph.add_node("verification_limit_reached", respond_after_verification_limit)
    graph.add_node("record_response", record_response)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard", route_after_guard, {"in_scope": "prepare", "blocked_sensitive": "guarded_response", "off_topic": "guarded_response"}
    )
    graph.add_edge("prepare", "classify_request")
    graph.add_edge("classify_request", "build_tool_call")
    graph.add_edge("build_tool_call", "tools")
    graph.add_edge("tools", "generate_response")
    graph.add_edge("generate_response", "verify_response")
    graph.add_conditional_edges(
        "verify_response",
        route_after_verification,
        {"verified": "record_response", "retry": "generate_response", "exhausted": "verification_limit_reached"},
    )
    graph.add_edge("verification_limit_reached", "record_response")
    graph.add_edge("record_response", END)
    graph.add_edge("guarded_response", END)
    return graph.compile(checkpointer=checkpointer)
