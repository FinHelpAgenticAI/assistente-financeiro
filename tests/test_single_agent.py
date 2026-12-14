import unittest
from typing import List

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.adapters.llm_adapter import LLMAdapter
from src.architectures.single_agent import build_single_agent
from src.guardrails import guard_router
from src.services.finance import item_price_variation, perform_financial_planning, query_expenses
from tests.test_workflow_verification import build_expense, sample_transactions, stub_settings, tool_results_by_name

APPROVED = AIMessage('{"satisfied": true, "feedback": ""}')


class FakeToolModel(GenericFakeChatModel):
    """Modelo falso que aceita bind_tools, devolve as mensagens roteirizadas e guarda os prompts de sistema recebidos."""

    system_prompts: List[str] = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs):
        self.system_prompts.extend(message.content for message in messages if isinstance(message, SystemMessage))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def build_agent(messages: List[AIMessage], checkpointer=None):
    model = FakeToolModel(messages=iter(messages), system_prompts=[])
    return build_single_agent(adapter=LLMAdapter(settings=stub_settings(), chat_model=model), checkpointer=checkpointer), model


def run_agent(messages: List[AIMessage], query: str) -> dict:
    agent, _ = build_agent(messages)
    return agent.invoke({"user_query": query, "transactions": sample_transactions()})


class SingleAgentTests(unittest.TestCase):
    def test_tool_result_is_read_from_messages(self) -> None:
        result = run_agent(
            [
                AIMessage("", tool_calls=[{"name": "calcular_planejamento_financeiro", "args": {}, "id": "1"}]),
                AIMessage("Entradas R$ 100,00, saídas R$ 20,00, saldo R$ 80,00."),
                APPROVED,
            ],
            "Faça meu planejamento financeiro.",
        )
        planning = tool_results_by_name(result)["calcular_planejamento_financeiro"]
        self.assertEqual(planning["total_entradas"], 100.0)
        self.assertEqual(planning["total_saidas"], 20.0)
        self.assertEqual(planning["saldo_final"], 80.0)
        self.assertIn("R$ 80,00", result["assistant_response"])

    def test_output_guard_redacts_cnpj(self) -> None:
        result = run_agent([AIMessage("O mercado tem CNPJ 90.000.000/0002-65."), APPROVED], "Quais foram meus gastos no mercado?")
        self.assertNotIn("90.000.000/0002-65", result["assistant_response"])
        self.assertIn("[DADO SENSIVEL REMOVIDO]", result["assistant_response"])

    def test_sensitive_request_never_reaches_model(self) -> None:
        result = run_agent([], "Qual é a minha senha bancária?")
        self.assertEqual(result["guard_route"], "blocked_sensitive")
        self.assertFalse(result.get("messages"))

    def test_rejected_answer_is_redone_with_the_verification_feedback(self) -> None:
        agent, model = build_agent(
            [
                AIMessage("", tool_calls=[{"name": "calcular_planejamento_financeiro", "args": {}, "id": "1"}]),
                AIMessage("Seu saldo é positivo."),
                AIMessage('{"satisfied": false, "feedback": "Informe o saldo exato."}'),
                AIMessage("Saldo de R$ 80,00."),
                APPROVED,
            ]
        )
        result = agent.invoke({"user_query": "Qual é o meu saldo?", "transactions": sample_transactions()})

        self.assertTrue(result["response_verified"])
        self.assertEqual(result["verification_attempts"], 2)
        self.assertEqual(result["assistant_response"], "Saldo de R$ 80,00.")
        # O agente refaz a resposta com o motivo da reprovação, e a resposta reprovada sai da conversa
        revision_prompts = [prompt for prompt in model.system_prompts if "# Revisão" in prompt]
        self.assertEqual(len(revision_prompts), 1)
        self.assertIn("Informe o saldo exato.", revision_prompts[0])
        final_answers = [message.content for message in result["messages"] if isinstance(message, AIMessage) and not message.tool_calls]
        self.assertEqual(final_answers, ["Saldo de R$ 80,00."])
        self.assertEqual(tool_results_by_name(result)["calcular_planejamento_financeiro"]["saldo_final"], 80.0)

    def test_follow_up_question_reaches_the_agent_with_the_conversation(self) -> None:
        agent, _ = build_agent(
            [
                AIMessage("", tool_calls=[{"name": "consultar_gastos", "args": {"categoria": "alimentacao"}, "id": "1"}]),
                AIMessage("R$ 20,00 com alimentação."),
                APPROVED,
                AIMessage("", tool_calls=[{"name": "consultar_gastos", "args": {"categoria": "alimentacao", "mes": "2026-11"}, "id": "2"}]),
                AIMessage("Nenhum gasto com alimentação em novembro."),
                APPROVED,
            ],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "conversa"}}
        agent.invoke({"user_query": "Quanto gastei com alimentação?", "transactions": sample_transactions()}, config)
        result = agent.invoke({"user_query": "E em novembro?"}, config)

        self.assertEqual(result["guard_route"], "in_scope")
        self.assertEqual(result["verification_attempts"], 1)
        self.assertEqual(tool_results_by_name(result)["consultar_gastos"]["filtros"]["mes"], "2026-11")


class InputGuardTests(unittest.TestCase):
    def test_question_without_keyword_needs_a_conversation(self) -> None:
        self.assertEqual(guard_router("E em novembro?"), "in_scope")
        self.assertEqual(guard_router("E aquela outra?"), "off_topic")
        self.assertEqual(guard_router("E aquela outra?", has_context=True), "in_scope")

    def test_sensitive_and_programming_questions_are_blocked_even_in_a_conversation(self) -> None:
        self.assertEqual(guard_router("E a minha senha?", has_context=True), "blocked_sensitive")
        self.assertEqual(guard_router("E um código em Python?", has_context=True), "off_topic")


class FinanceToolsTests(unittest.TestCase):
    def test_consultar_gastos_filters_expenses(self) -> None:
        result = query_expenses(sample_transactions(), category="alimentacao")
        self.assertEqual(result["quantidade_notas"], 1)
        self.assertEqual(result["total_gasto"], 20.0)
        self.assertNotIn("cnpj", str(result).lower())

    def test_expense_before_income_in_the_same_month_is_not_a_risk(self) -> None:
        transactions = sample_transactions() + [build_expense("ANTES-DO-SALARIO", "2026-12-01T08:00:00", "alimentacao", "50.00")]
        result = perform_financial_planning(transactions)
        self.assertFalse(result["risco_divida_superar_saldo"])
        self.assertIsNone(result["mes_primeiro_risco"])

    def test_month_closing_with_negative_balance_is_a_risk(self) -> None:
        transactions = sample_transactions() + [build_expense("NOV-1", "2026-11-10T12:00:00", "moradia", "40.00")]
        result = perform_financial_planning(transactions)
        self.assertTrue(result["risco_divida_superar_saldo"])
        self.assertEqual(result["mes_primeiro_risco"], "2026-11")

    def test_variacao_preco_item_not_found_lists_items(self) -> None:
        result = item_price_variation(sample_transactions(), "arroz")
        self.assertFalse(result["encontrado"])


if __name__ == "__main__":
    unittest.main()
