import unittest
from typing import List, Set

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage

from src.adapters.llm_adapter import LLMAdapter
from src.architectures.multi_agent import build_multi_agent
from tests.test_workflow_verification import sample_transactions, stub_settings, tool_results_by_name

APPROVED = AIMessage('{"satisfied": true, "feedback": ""}')


class FakeToolModel(GenericFakeChatModel):
    """Modelo falso que registra as ferramentas vinculadas e devolve mensagens roteirizadas."""

    bound_tool_sets: List[Set[str]] = []
    seen_message_counts: List[int] = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_sets.append({tool.name for tool in tools})
        return self

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs):
        self.seen_message_counts.append(len(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def run_multi_agent(messages: List[AIMessage], query: str) -> tuple[dict, FakeToolModel]:
    model = FakeToolModel(messages=iter(messages), bound_tool_sets=[], seen_message_counts=[])
    agent = build_multi_agent(adapter=LLMAdapter(settings=stub_settings(), chat_model=model))
    result = agent.invoke({"user_query": query, "transactions": sample_transactions()})
    return result, model


class MultiAgentTests(unittest.TestCase):
    def test_specialist_tool_result_reaches_supervisor_messages(self) -> None:
        result, model = run_multi_agent(
            [
                AIMessage(
                    "",
                    tool_calls=[{"name": "planejador_financeiro", "args": {"task": "Calcule meu planejamento financeiro."}, "id": "sup-1"}],
                ),
                AIMessage("", tool_calls=[{"name": "calcular_planejamento_financeiro", "args": {}, "id": "spec-1"}]),
                AIMessage("Entradas R$ 100,00, saídas R$ 20,00, saldo R$ 80,00."),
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
        # Supervisor só enxerga os subagentes; especialista só enxerga suas duas ferramentas
        self.assertEqual(model.bound_tool_sets[0], {"analista_gastos", "planejador_financeiro"})
        self.assertEqual(model.bound_tool_sets[1], {"calcular_planejamento_financeiro", "analisar_historico_mensal"})

    def test_output_guard_redacts_cnpj(self) -> None:
        result, _ = run_multi_agent([AIMessage("O mercado tem CNPJ 90.000.000/0002-65."), APPROVED], "Quais foram meus gastos no mercado?")
        self.assertNotIn("90.000.000/0002-65", result["assistant_response"])
        self.assertIn("[DADO SENSIVEL REMOVIDO]", result["assistant_response"])

    def test_sensitive_request_never_reaches_model(self) -> None:
        result, model = run_multi_agent([], "Qual é a minha senha bancária?")
        self.assertEqual(result["guard_route"], "blocked_sensitive")
        self.assertFalse(result.get("messages"))
        self.assertEqual(model.seen_message_counts, [])

    def test_composite_delegation_calls_both_specialists_and_propagates_results(self) -> None:
        result, model = run_multi_agent(
            [
                AIMessage(
                    "",
                    tool_calls=[{"name": "analista_gastos", "args": {"task": "Consulte gastos na categoria alimentacao."}, "id": "sup-1"}],
                ),
                AIMessage("", tool_calls=[{"name": "consultar_gastos", "args": {"categoria": "alimentacao"}, "id": "gastos-1"}]),
                AIMessage("Gastos em alimentação: R$ 20,00 em 1 nota no Mercado."),
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "planejador_financeiro",
                            "args": {"task": "Analise o histórico mensal de entradas e saídas."},
                            "id": "sup-2",
                        }
                    ],
                ),
                AIMessage("", tool_calls=[{"name": "analisar_historico_mensal", "args": {}, "id": "hist-1"}]),
                AIMessage("Dezembro de 2026: entradas R$ 100,00, saídas R$ 20,00, saldo R$ 80,00."),
                AIMessage(
                    "Você gastou R$ 20,00 em alimentação e, em dezembro de 2026, "
                    "teve entradas de R$ 100,00, saídas de R$ 20,00 e saldo de R$ 80,00."
                ),
                APPROVED,
            ],
            "Quanto gastei em alimentação e qual meu histórico mensal?",
        )
        results = tool_results_by_name(result)
        self.assertEqual(set(results), {"consultar_gastos", "analisar_historico_mensal"})
        history = results["analisar_historico_mensal"]
        self.assertEqual(history["historico_entradas_mensais"], {"2026-12": 100.0})
        self.assertEqual(history["historico_saidas_mensais"], {"2026-12": 20.0})
        self.assertEqual(history["saldo_mensal"], {"2026-12": 80.0})
        self.assertEqual(history["mes_pico_gastos"], "2026-12")
        self.assertEqual(history["valor_pico_gastos"], 20.0)
        self.assertIn("R$ 20,00", result["assistant_response"])
        self.assertIn("R$ 80,00", result["assistant_response"])

        # Isolamento de contexto: supervisor só vê chamadas aos subagentes e o segundo especialista
        # inicia com [SystemMessage, HumanMessage(task)] (2 mensagens), sem o histórico do supervisor
        supervisor_tool_names = {call["name"] for msg in result["messages"] if isinstance(msg, AIMessage) for call in msg.tool_calls}
        self.assertEqual(supervisor_tool_names, {"analista_gastos", "planejador_financeiro"})
        self.assertEqual(
            model.bound_tool_sets,
            [
                {"analista_gastos", "planejador_financeiro"},
                {"consultar_gastos", "variacao_preco_item"},
                {"consultar_gastos", "variacao_preco_item"},
                {"analista_gastos", "planejador_financeiro"},
                {"calcular_planejamento_financeiro", "analisar_historico_mensal"},
                {"calcular_planejamento_financeiro", "analisar_historico_mensal"},
                {"analista_gastos", "planejador_financeiro"},
            ],
        )
        # Cada especialista inicia com 2 mensagens (System + Human da tarefa), mesmo no segundo subagente
        self.assertEqual(model.seen_message_counts[1], 2)
        self.assertEqual(model.seen_message_counts[4], 2)

    def test_parallel_specialist_tool_calls_keep_both_results(self) -> None:
        result, _ = run_multi_agent(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "planejador_financeiro",
                            "args": {"task": "Faça meu planejamento e analise o histórico mensal."},
                            "id": "sup-1",
                        }
                    ],
                ),
                AIMessage(
                    "",
                    tool_calls=[
                        {"name": "calcular_planejamento_financeiro", "args": {}, "id": "p-1"},
                        {"name": "analisar_historico_mensal", "args": {}, "id": "h-1"},
                    ],
                ),
                AIMessage("Saldo R$ 80,00; pico em dezembro de 2026."),
                AIMessage("Saldo R$ 80,00; pico em dezembro de 2026."),
                APPROVED,
            ],
            "Faça meu planejamento financeiro e analise o histórico mensal.",
        )
        results = tool_results_by_name(result)
        self.assertEqual(results["calcular_planejamento_financeiro"]["total_entradas"], 100.0)
        self.assertEqual(results["analisar_historico_mensal"]["mes_pico_gastos"], "2026-12")

    def test_supervisor_answer_is_verified_against_specialist_facts(self) -> None:
        result, _ = run_multi_agent(
            [
                AIMessage("", tool_calls=[{"name": "planejador_financeiro", "args": {"task": "Calcule o saldo."}, "id": "sup-1"}]),
                AIMessage("", tool_calls=[{"name": "calcular_planejamento_financeiro", "args": {}, "id": "p-1"}]),
                AIMessage("Saldo R$ 80,00."),
                AIMessage("Seu saldo é de R$ 90,00."),
                AIMessage('{"satisfied": false, "feedback": "O saldo calculado é R$ 80,00."}'),
                AIMessage("Seu saldo é de R$ 80,00."),
                APPROVED,
            ],
            "Qual é o meu saldo?",
        )
        self.assertTrue(result["response_verified"])
        self.assertEqual(result["verification_attempts"], 2)
        self.assertEqual(result["assistant_response"], "Seu saldo é de R$ 80,00.")
        self.assertNotIn("R$ 90,00", [message.content for message in result["messages"]])


if __name__ == "__main__":
    unittest.main()
