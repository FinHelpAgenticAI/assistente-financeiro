import unittest
from typing import List

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.adapters.llm_adapter import LLMAdapter
from src.agents.single_agent import build_single_agent
from src.services.finance_tools import consultar_gastos, variacao_preco_item
from tests.test_workflow_verification import sample_transactions


class FakeToolModel(GenericFakeChatModel):
    """Modelo falso que aceita bind_tools e devolve as mensagens roteirizadas."""

    def bind_tools(self, tools, **kwargs):
        return self


def run_agent(messages: List[AIMessage], query: str) -> dict:
    model = FakeToolModel(messages=iter(messages))
    agent = build_single_agent(adapter=LLMAdapter(chat_model=model))
    return agent.invoke({"user_query": query, "transactions": sample_transactions()})


class SingleAgentTests(unittest.TestCase):
    def test_tool_call_fills_same_state_keys_as_workflow(self) -> None:
        result = run_agent(
            [
                AIMessage("", tool_calls=[{"name": "calcular_planejamento_financeiro", "args": {}, "id": "1"}]),
                AIMessage("Entradas R$ 100,00, saídas R$ 20,00, saldo R$ 80,00."),
            ],
            "Faça meu planejamento financeiro.",
        )
        self.assertEqual(result["intent"], "plan_current_month")
        self.assertEqual(result["total_entradas"], 100.0)
        self.assertEqual(result["total_saidas"], 20.0)
        self.assertEqual(result["saldo_final"], 80.0)
        self.assertIn("R$ 80,00", result["assistant_response"])

    def test_output_guard_redacts_cnpj(self) -> None:
        result = run_agent(
            [AIMessage("O mercado tem CNPJ 90.000.000/0002-65.")],
            "Quais foram meus gastos no mercado?",
        )
        self.assertNotIn("90.000.000/0002-65", result["assistant_response"])
        self.assertIn("[DADO SENSIVEL REMOVIDO]", result["assistant_response"])

    def test_sensitive_request_never_reaches_model(self) -> None:
        result = run_agent([], "Qual é a minha senha bancária?")
        self.assertEqual(result["guard_route"], "blocked_sensitive")
        self.assertFalse(result.get("messages"))


class FinanceToolsTests(unittest.TestCase):
    def test_consultar_gastos_filters_expenses(self) -> None:
        result = consultar_gastos(sample_transactions(), categoria="alimentacao")
        self.assertEqual(result["quantidade_notas"], 1)
        self.assertEqual(result["total_gasto"], 20.0)
        self.assertNotIn("cnpj", str(result).lower())

    def test_variacao_preco_item_not_found_lists_items(self) -> None:
        result = variacao_preco_item(sample_transactions(), "arroz")
        self.assertFalse(result["encontrado"])


if __name__ == "__main__":
    unittest.main()
