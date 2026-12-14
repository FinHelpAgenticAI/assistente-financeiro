import unittest
from typing import Dict, List, Optional

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from src.adapters.llm_adapter import LLMAdapter
from src.config import Settings
from src.schemas.models import NFE, FinancialRequest
from src.architectures.workflow import build_workflow
from src.utils.messages import get_tool_results


def stub_settings() -> Settings:
    """Credenciais fictícias: são obrigatórias mesmo com modelo falso, e não se lê o .env."""
    return Settings(_env_file=None, llm_provider="google_genai", google_api_key="chave-de-teste", google_model="modelo-de-teste")


def tool_results_by_name(result: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    """Resultado de cada ferramenta chamada na pergunta, indexado pelo nome da ferramenta."""
    return {item["tool"]: item["result"] for item in get_tool_results(result["messages"])}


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


def rice_purchase(note_id: str, date: str, unit_price: str) -> NFE:
    item = {
        "codigo": "ARROZ-5KG", "descricao": "Arroz Tipo 1 5kg", "categoria_item": "mercearia", "quantidade": 1,
        "unidade": "un", "valor_unitario": unit_price, "valor_total": unit_price, "marca": "Teste", "detalhes_produto": "",
    }
    return NFE.model_validate(
        {
            "nota_id": note_id, "tipo_movimentacao": "saida", "data_emissao": date, "estabelecimento": {"nome": "Mercado"},
            "categoria_principal": "alimentacao", "forma_pagamento": "pix", "itens": [item], "valor_desconto": "0.00",
            "valor_total_nota": unit_price, "texto_ocr_simulado": "",
        }
    )


class FakeClassifierChatModel(FakeListChatModel):
    """Modelo falso do workflow: devolve a classificação pronta em with_structured_output e as respostas de texto em sequência."""

    request: FinancialRequest

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(self.classify)

    def classify(self, _prompt) -> FinancialRequest:
        return self.request


PLANNING_REQUEST = FinancialRequest(intent="plan_current_month")


class WorkflowVerificationTests(unittest.TestCase):
    def invoke_with_responses(
        self, responses: List[str], query: str = "Faça meu planejamento financeiro.", transactions: Optional[List[NFE]] = None, request: FinancialRequest = PLANNING_REQUEST
    ) -> dict[str, object]:
        adapter = LLMAdapter(settings=stub_settings(), chat_model=FakeClassifierChatModel(responses=responses, request=request))
        workflow = build_workflow(adapter=adapter)
        return workflow.invoke({"user_query": query, "transactions": transactions or sample_transactions()})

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


    def test_expense_query_route_calls_consultar_gastos(self) -> None:
        responses = ["Você gastou R$ 20,00 em alimentação, em 1 nota.", '{"satisfied": true, "feedback": ""}']
        result = self.invoke_with_responses(responses, query="Quanto gastei com alimentação?", request=FinancialRequest(intent="query_spending", category="alimentacao"))

        self.assertEqual(result["intent"], "query_spending")
        expenses = tool_results_by_name(result)["consultar_gastos"]
        self.assertEqual(expenses["filtros"]["categoria"], "alimentacao")
        self.assertEqual(expenses["total_gasto"], 20.0)
        self.assertTrue(result["response_verified"])

    def test_price_variation_route_calls_variacao_preco_item(self) -> None:
        transactions = sample_transactions() + [rice_purchase("ARROZ-1", "2026-10-05T10:00:00", "20.00"), rice_purchase("ARROZ-2", "2026-12-05T10:00:00", "25.00")]
        responses = ["O arroz passou de R$ 20,00 para R$ 25,00, alta de 25%.", '{"satisfied": true, "feedback": ""}']
        result = self.invoke_with_responses(responses, query="O arroz ficou mais caro?", transactions=transactions, request=FinancialRequest(intent="price_variation", item="arroz"))

        self.assertEqual(result["intent"], "price_variation")
        variation = tool_results_by_name(result)["variacao_preco_item"]
        self.assertEqual(variation["compras"], 2)
        self.assertEqual(variation["variacao_percentual"], 25.0)
        self.assertTrue(result["response_verified"])


if __name__ == "__main__":
    unittest.main()
