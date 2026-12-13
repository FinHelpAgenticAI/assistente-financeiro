import unittest
from typing import List

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.adapters.llm_adapter import LLMAdapter
from src.config import Settings
from src.schemas.models import NFE
from src.architectures.workflow import build_workflow


def stub_settings() -> Settings:
    """Credenciais fictícias: são obrigatórias mesmo com modelo falso, e não se lê o .env."""
    return Settings(_env_file=None, llm_provider="google_genai", google_api_key="chave-de-teste", google_model="modelo-de-teste")


def sample_transactions() -> List[NFE]:
    return [
        NFE.model_validate(
            {
                "nota_id": "TEST-INCOME",
                "tipo_movimentacao": "entrada",
                "data_emissao": "2026-12-01T09:00:00",
                "estabelecimento": {"nome": "Empregador"},
                "categoria_principal": "salario",
                "forma_pagamento": "transferencia",
                "itens": [],
                "valor_desconto": "0.00",
                "valor_total_nota": "100.00",
                "texto_ocr_simulado": "",
            }
        ),
        NFE.model_validate(
            {
                "nota_id": "TEST-EXPENSE",
                "tipo_movimentacao": "saida",
                "data_emissao": "2026-12-02T12:00:00",
                "estabelecimento": {"nome": "Mercado"},
                "categoria_principal": "alimentacao",
                "forma_pagamento": "pix",
                "itens": [],
                "valor_desconto": "0.00",
                "valor_total_nota": "20.00",
                "texto_ocr_simulado": "",
            }
        ),
    ]


class WorkflowVerificationTests(unittest.TestCase):
    def invoke_with_responses(self, responses: List[str]) -> dict[str, object]:
        adapter = LLMAdapter(settings=stub_settings(), chat_model=FakeListChatModel(responses=responses))
        workflow = build_workflow(adapter=adapter)
        return workflow.invoke({"user_query": "Faça meu planejamento financeiro.", "transactions": sample_transactions()})

    def test_failed_verification_retries_response_generation(self) -> None:
        result = self.invoke_with_responses(
            [
                "Seu saldo é positivo.",
                '{"satisfied": false, "feedback": "Informe entradas, saídas e saldo exatos."}',
                "Entradas R$ 100,00; saídas R$ 20,00; saldo R$ 80,00. Separe uma reserva. Revise gastos. Programe contas.",
                '{"satisfied": true, "feedback": ""}',
            ]
        )

        self.assertTrue(result["response_verified"])
        self.assertEqual(result["verification_attempts"], 2)
        self.assertIn("Entradas R$ 100,00", result["assistant_response"])

    def test_stops_after_five_failed_verifications(self) -> None:
        responses: List[str] = []
        for _ in range(5):
            responses.extend(["Resposta candidata.", '{"satisfied": false, "feedback": "Inclua os totais."}'])

        result = self.invoke_with_responses(responses)

        self.assertFalse(result["response_verified"])
        self.assertEqual(result["verification_attempts"], 5)
        self.assertIn("após cinco tentativas", result["assistant_response"])


if __name__ == "__main__":
    unittest.main()
