"""Ciclo de verificação da resposta, comum às três arquiteturas.

A resposta final de cada pergunta é verificada contra os fatos de todas as ferramentas
chamadas nela, os mesmos que quem respondeu viu. Se for reprovada, a resposta sai da
conversa e o motivo volta para quem respondeu (o nó de resposta do workflow, o agente
ou o supervisor), que a refaz. Depois de cinco reprovações, uma resposta fixa encerra
a pergunta.

    resposta -> verify_response -(aprovada)-> END
                verify_response -(reprovada)-> discard_response -> resposta
                verify_response -(5 reprovações)-> verification_limit_reached -> END
"""

import json
from functools import partial
from typing import Dict, List, Literal, Tuple

from langchain_core.messages import AIMessage, RemoveMessage
from langgraph.graph import END, StateGraph

from src.adapters.llm_adapter import LLMAdapter
from src.prompts.templates import AGENT_REVISION_PROMPT, RESPONSE_VERIFICATION_PROMPT
from src.schemas.models import FinancialPlanningState, ToolResult
from src.utils.messages import format_conversation, get_tool_results

MAX_VERIFICATION_ATTEMPTS = 5

# Chaves de cada ferramenta que entram nos fatos lidos pelo modelo (o resto é apoio, como as datas de cada compra)
TOOL_FACT_KEYS: Dict[str, Tuple[str, ...]] = {
    "calcular_planejamento_financeiro": (
        "total_entradas", "total_saidas", "saldo_final", "saldo_inicial_assumido",
        "risco_divida_superar_saldo", "mes_primeiro_risco", "resumo_risco", "dicas_organizacao_financeira",
    ),
    "analisar_historico_mensal": (
        "historico_entradas_mensais", "historico_saidas_mensais", "saldo_mensal",
        "mes_pico_gastos", "valor_pico_gastos", "mes_menor_gasto",
        "valor_menor_gasto", "meses_saidas_superam_entradas", "resumo_historico",
    ),
    "consultar_gastos": (
        "filtros", "quantidade_notas", "total_gasto", "gasto_por_categoria",
        "maiores_notas", "categorias_disponiveis",
    ),
    "variacao_preco_item": (
        "item", "encontrado", "compras", "primeiro_preco", "ultimo_preco",
        "menor_preco", "maior_preco", "variacao_percentual", "itens_disponiveis",
    ),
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

VerificationRoute = Literal["verified", "retry", "exhausted"]


def filter_tool_facts(tool_result: ToolResult) -> Dict[str, object]:
    keys = TOOL_FACT_KEYS.get(tool_result["tool"])
    if keys is None:
        return tool_result["result"]
    return {key: tool_result["result"][key] for key in keys if key in tool_result["result"]}


def get_turn_facts(state: FinancialPlanningState) -> List[Dict[str, object]]:
    """Fatos de todas as ferramentas chamadas na pergunta atual, com o nome de cada ferramenta."""
    return [{"ferramenta": tool_result["tool"], "dados": filter_tool_facts(tool_result)} for tool_result in get_tool_results(state.get("messages", []))]


def build_system_prompt(prompt: str, state: FinancialPlanningState) -> str:
    """Prompt de sistema do agente ou do supervisor, com o motivo da reprovação quando a resposta anterior foi reprovada."""
    if state.get("verification_attempts", 0) > 0 and not state.get("response_verified", False):
        return prompt + AGENT_REVISION_PROMPT.format(verification_feedback=state.get("verification_feedback", ""))
    return prompt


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


def verify_response(state: FinancialPlanningState, llm: LLMAdapter) -> FinancialPlanningState:
    user_query = state.get("user_query")
    assistant_response = state.get("assistant_response")
    if user_query is None or assistant_response is None:
        raise ValueError("A pergunta do usuário e a resposta gerada são obrigatórias para a verificação.")

    values = {
        "conversation": format_conversation(state.get("messages", [])),
        "user_query": user_query,
        "answer_facts": json.dumps(get_turn_facts(state), ensure_ascii=False, default=str),
        "assistant_response": assistant_response,
    }
    satisfied, feedback = parse_verification(llm.invoke_prompt(RESPONSE_VERIFICATION_PROMPT, values))
    return {"response_verified": satisfied, "verification_attempts": state.get("verification_attempts", 0) + 1, "verification_feedback": feedback}


def route_after_verification(state: FinancialPlanningState) -> VerificationRoute:
    if state.get("response_verified", False):
        return "verified"
    if state.get("verification_attempts", 0) < MAX_VERIFICATION_ATTEMPTS:
        return "retry"
    return "exhausted"


def get_last_response(state: FinancialPlanningState) -> AIMessage:
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or last.tool_calls:
        raise ValueError("A verificação exige que a última mensagem seja a resposta final do modelo.")
    return last


def discard_response(state: FinancialPlanningState) -> FinancialPlanningState:
    """Tira a resposta reprovada da conversa, para que quem respondeu a refaça a partir dos mesmos fatos."""
    return {"messages": [RemoveMessage(id=get_last_response(state).id)]}


def respond_after_verification_limit(state: FinancialPlanningState) -> FinancialPlanningState:
    if state.get("verification_attempts") != MAX_VERIFICATION_ATTEMPTS:
        raise ValueError("A resposta de limite de verificação exige cinco tentativas.")
    return {"assistant_response": VERIFICATION_LIMIT_RESPONSE, "messages": [RemoveMessage(id=get_last_response(state).id), AIMessage(VERIFICATION_LIMIT_RESPONSE)]}


def add_verification_cycle(graph: StateGraph, llm: LLMAdapter, response_node: str, retry_node: str) -> None:
    """Liga o ciclo de verificação depois de response_node; uma reprovação volta para retry_node."""
    graph.add_node("verify_response", partial(verify_response, llm=llm))
    graph.add_node("discard_response", discard_response)
    graph.add_node("verification_limit_reached", respond_after_verification_limit)
    graph.add_edge(response_node, "verify_response")
    graph.add_conditional_edges(
        "verify_response", route_after_verification, {"verified": END, "retry": "discard_response", "exhausted": "verification_limit_reached"}
    )
    graph.add_edge("discard_response", retry_node)
    graph.add_edge("verification_limit_reached", END)
