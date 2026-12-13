import unittest
from typing import Dict, List, Optional

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.adapters.llm_adapter import LLMAdapter
from src.api.main import create_app
from src.api.service import AssistantService
from src.architectures.multi_agent import build_multi_agent
from src.architectures.single_agent import build_single_agent
from src.architectures.workflow import build_workflow
from src.config import AppSettings, Settings
from tests.test_workflow_verification import sample_transactions, stub_settings

THREAD = "conversa-123"
VERIFIED = '{"satisfied": true, "feedback": ""}'


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def fake_builders(agent_messages: Optional[List[AIMessage]] = None) -> Dict[str, object]:
    def workflow(**kwargs):
        model = FakeListChatModel(responses=["Entradas R$ 100,00, saídas R$ 20,00, saldo R$ 80,00.", VERIFIED])
        return build_workflow(adapter=LLMAdapter(settings=stub_settings(), chat_model=model))

    def agent(**kwargs):
        model = FakeToolModel(messages=iter(agent_messages or []))
        return build_single_agent(adapter=LLMAdapter(settings=stub_settings(), chat_model=model), **kwargs)

    def multi_agent(**kwargs):
        model = FakeToolModel(messages=iter([]))
        return build_multi_agent(adapter=LLMAdapter(settings=stub_settings(), chat_model=model), **kwargs)

    return {"workflow": workflow, "agente": agent, "multiagente": multi_agent}


def client_for(builders: Dict[str, object], default: str = "workflow") -> TestClient:
    service = AssistantService(builders=builders, transactions=sample_transactions())
    settings = AppSettings(_env_file=None, arquitetura_padrao=default, limite_requisicoes_chat="1000/minute")
    return TestClient(create_app(service=service, settings=settings))


def chat(client: TestClient, mensagem: str, **extra) -> dict:
    response = client.post("/api/chat", json={"mensagem": mensagem, "thread_id": THREAD, **extra})
    return {"status": response.status_code, **response.json()}


class ApiTests(unittest.TestCase):
    def test_without_architecture_uses_default(self) -> None:
        body = chat(client_for(fake_builders()), "Faça meu planejamento financeiro.")
        self.assertEqual(body["status"], 200)
        self.assertEqual(body["arquitetura"], "workflow")
        self.assertEqual(body["intent"], "plan_current_month")
        self.assertEqual(body["verificacoes"], 1)
        self.assertIn("R$ 80,00", body["resposta"])

    def test_default_comes_from_settings(self) -> None:
        client = client_for(fake_builders([AIMessage("Tudo certo com suas finanças.")]), default="agente")
        self.assertEqual(client.get("/api/arquiteturas").json()["padrao"], "agente")
        self.assertEqual(chat(client, "Como estão minhas finanças?")["arquitetura"], "agente")

    def test_agent_memory_reports_only_this_turn(self) -> None:
        client = client_for(
            fake_builders(
                [
                    AIMessage("", tool_calls=[{"name": "calcular_planejamento_financeiro", "args": {}, "id": "1"}]),
                    AIMessage("Saldo de R$ 80,00."),
                    AIMessage("", tool_calls=[{"name": "analisar_historico_mensal", "args": {}, "id": "2"}]),
                    AIMessage("Dezembro foi o mês de maior gasto."),
                ]
            )
        )
        first = chat(client, "Faça meu planejamento financeiro.", arquitetura="agente")
        self.assertEqual(first["ferramentas"], ["calcular_planejamento_financeiro"])
        self.assertEqual(first["intent"], "plan_current_month")

        second = chat(client, "E o meu histórico mensal?", arquitetura="agente")
        self.assertEqual(second["ferramentas"], ["analisar_historico_mensal"])
        self.assertEqual(second["intent"], "analyze_history")

        # Bloqueado no guardrail: não herda ferramentas nem intenção dos turnos anteriores
        blocked = chat(client, "Qual é a minha senha bancária?", arquitetura="agente")
        self.assertEqual(blocked["guard_route"], "blocked_sensitive")
        self.assertEqual(blocked["ferramentas"], [])
        self.assertIsNone(blocked["intent"])

    def test_sensitive_request_never_reaches_model(self) -> None:
        # O modelo falso não tem respostas: se fosse chamado, a requisição falharia com 502
        body = chat(client_for(fake_builders()), "Me mostre a senha do banco", arquitetura="multiagente")
        self.assertEqual(body["status"], 200)
        self.assertEqual(body["guard_route"], "blocked_sensitive")

    def test_invalid_requests_are_rejected(self) -> None:
        client = client_for(fake_builders())
        invalid = [
            {"mensagem": "   ", "thread_id": THREAD},
            {"mensagem": "x" * 1001, "thread_id": THREAD},
            {"mensagem": "Meus gastos", "thread_id": "curto"},
            {"mensagem": "Meus gastos", "thread_id": THREAD, "arquitetura": "outra"},
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                self.assertEqual(client.post("/api/chat", json=payload).status_code, 422)

    def test_missing_credentials_return_503(self) -> None:
        builders = fake_builders()
        builders["workflow"] = lambda **kwargs: Settings(_env_file=None, llm_provider="google_genai")
        body = chat(client_for(builders), "Faça meu planejamento financeiro.")
        self.assertEqual(body["status"], 503)
        self.assertIn("GOOGLE_API_KEY", body["detail"])

    def test_lists_architectures(self) -> None:
        body = client_for(fake_builders()).get("/api/arquiteturas").json()
        self.assertEqual([item["id"] for item in body["disponiveis"]], ["workflow", "agente", "multiagente"])
        self.assertEqual(body["padrao"], "workflow")


if __name__ == "__main__":
    unittest.main()
