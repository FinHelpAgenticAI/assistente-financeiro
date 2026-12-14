import unittest
from functools import partial
from typing import Dict, List, Optional

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.adapters.llm_adapter import LLMAdapter
from src.api.main import create_app
from src.api.service import AssistantService
from src.architectures.multi_agent import build_multi_agent
from src.architectures.single_agent import build_single_agent
from src.architectures.workflow import build_workflow
from src.config import AppSettings, Settings
from src.schemas.models import FinancialRequest, RequestClassification
from tests.test_workflow_verification import FakeClassifierChatModel, PLANNING_CLASSIFICATION, classify_as, sample_transactions, stub_settings

VERIFIED_RESPONSE = '{"satisfied": true, "feedback": ""}'

THREAD = "conversa-123"
APPROVED = AIMessage(VERIFIED_RESPONSE)
PLANNING_ANSWER = "Entradas R$ 100,00, saídas R$ 20,00, saldo R$ 80,00."


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def build_fake_workflow(classifications: List[RequestClassification], responses: List[str], **kwargs):
    model = FakeClassifierChatModel(responses=responses, classifications=classifications, classification_prompts=[])
    return build_workflow(adapter=LLMAdapter(settings=stub_settings(), chat_model=model), **kwargs)


def build_fake_agent(builder, messages: List[AIMessage], **kwargs):
    model = FakeToolModel(messages=iter(messages))
    return builder(adapter=LLMAdapter(settings=stub_settings(), chat_model=model), **kwargs)


def build_without_credentials(**kwargs):
    return Settings(_env_file=None, llm_provider="google_genai")


def fake_builders(
    agent_messages: Optional[List[AIMessage]] = None,
    classifications: Optional[List[RequestClassification]] = None,
    workflow_responses: Optional[List[str]] = None,
) -> Dict[str, object]:
    return {
        "workflow": partial(build_fake_workflow, classifications or [PLANNING_CLASSIFICATION], workflow_responses or [PLANNING_ANSWER, VERIFIED_RESPONSE]),
        "agente": partial(build_fake_agent, build_single_agent, agent_messages or []),
        "multiagente": partial(build_fake_agent, build_multi_agent, []),
    }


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
        self.assertEqual(body["intencoes"], ["plan_current_month"])
        self.assertEqual(body["ferramentas"], ["calcular_planejamento_financeiro"])
        self.assertEqual(body["verificacoes"], 1)
        self.assertIn("R$ 80,00", body["resposta"])

    def test_default_comes_from_settings(self) -> None:
        client = client_for(fake_builders([AIMessage("Tudo certo com suas finanças."), APPROVED]), default="agente")
        self.assertEqual(client.get("/api/arquiteturas").json()["padrao"], "agente")
        self.assertEqual(chat(client, "Como estão minhas finanças?")["arquitetura"], "agente")

    def test_agent_memory_reports_only_this_turn(self) -> None:
        client = client_for(
            fake_builders(
                [
                    AIMessage("", tool_calls=[{"name": "calcular_planejamento_financeiro", "args": {}, "id": "1"}]),
                    AIMessage("Saldo de R$ 80,00."),
                    APPROVED,
                    AIMessage("", tool_calls=[{"name": "analisar_historico_mensal", "args": {}, "id": "2"}]),
                    AIMessage("Dezembro foi o mês de maior gasto."),
                    APPROVED,
                ]
            )
        )
        first = chat(client, "Faça meu planejamento financeiro.", arquitetura="agente")
        self.assertEqual(first["ferramentas"], ["calcular_planejamento_financeiro"])
        self.assertEqual(first["intencoes"], ["plan_current_month"])
        self.assertEqual(first["verificacoes"], 1)

        second = chat(client, "E o meu histórico mensal?", arquitetura="agente")
        self.assertEqual(second["ferramentas"], ["analisar_historico_mensal"])
        self.assertEqual(second["intencoes"], ["analyze_history"])

        # Bloqueado no guardrail: não herda ferramentas, intenções nem verificações dos turnos anteriores
        blocked = chat(client, "Qual é a minha senha bancária?", arquitetura="agente")
        self.assertEqual(blocked["guard_route"], "blocked_sensitive")
        self.assertEqual(blocked["ferramentas"], [])
        self.assertEqual(blocked["intencoes"], [])
        self.assertEqual(blocked["verificacoes"], 0)

    def test_workflow_remembers_the_conversation(self) -> None:
        classifications = [
            classify_as(FinancialRequest(intent="query_spending", category="alimentacao", month="2026-12")),
            classify_as(FinancialRequest(intent="query_spending", category="alimentacao", month="2026-11")),
        ]
        responses = ["R$ 20,00 em dezembro.", VERIFIED_RESPONSE, "Nada em novembro.", VERIFIED_RESPONSE]
        client = client_for(fake_builders(classifications=classifications, workflow_responses=responses))
        chat(client, "Quanto gastei com alimentação em dezembro?")
        follow_up = chat(client, "E em novembro?")

        self.assertEqual(follow_up["status"], 200)
        self.assertEqual(follow_up["guard_route"], "in_scope")
        self.assertEqual(follow_up["intencoes"], ["query_spending"])
        self.assertEqual(follow_up["ferramentas"], ["consultar_gastos"])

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
        builders["workflow"] = build_without_credentials
        body = chat(client_for(builders), "Faça meu planejamento financeiro.")
        self.assertEqual(body["status"], 503)
        self.assertIn("GOOGLE_API_KEY", body["detail"])

    def test_lists_architectures(self) -> None:
        body = client_for(fake_builders()).get("/api/arquiteturas").json()
        self.assertEqual([item["id"] for item in body["disponiveis"]], ["workflow", "agente", "multiagente"])
        self.assertEqual(body["padrao"], "workflow")


if __name__ == "__main__":
    unittest.main()
