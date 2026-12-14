import unittest
from typing import Dict, List, Optional

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.adapters.llm_adapter import LLMAdapter
from src.config import Settings
from langgraph.checkpoint.memory import InMemorySaver

from src.schemas.models import NFE, FinancialRequest, RequestClassification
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


def build_expense(note_id: str, date: str, category: str, amount: str) -> NFE:
    return NFE.model_validate(
        {
            "nota_id": note_id, "tipo_movimentacao": "saida", "data_emissao": date, "estabelecimento": {"nome": "Loja"},
            "categoria_principal": category, "forma_pagamento": "pix", "itens": [], "valor_desconto": "0.00",
            "valor_total_nota": amount, "texto_ocr_simulado": "",
        }
    )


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


def classify_as(*requests: FinancialRequest) -> RequestClassification:
    return RequestClassification(related_to_finances=True, requests=list(requests))


class FakeClassifierChatModel(FakeListChatModel):
    """Modelo falso do workflow: devolve as classificações prontas em with_structured_output, uma por pergunta,
    e as respostas de texto em sequência; guarda os prompts de classificação recebidos."""

    classifications: List[RequestClassification]
    classification_prompts: List[str] = []

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(self.classify)

    def classify(self, prompt) -> RequestClassification:
        self.classification_prompts.append(prompt.to_string())
        return self.classifications.pop(0) if len(self.classifications) > 1 else self.classifications[0]


PLANNING_CLASSIFICATION = classify_as(FinancialRequest(intent="plan_current_month"))
APPROVED = '{"satisfied": true, "feedback": ""}'


class WorkflowVerificationTests(unittest.TestCase):
    def invoke_with_responses(
        self,
        responses: List[str],
        query: str = "Faça meu planejamento financeiro.",
        transactions: Optional[List[NFE]] = None,
        classification: RequestClassification = PLANNING_CLASSIFICATION,
    ) -> dict[str, object]:
        adapter = LLMAdapter(settings=stub_settings(), chat_model=FakeClassifierChatModel(responses=responses, classifications=[classification]))
        workflow = build_workflow(adapter=adapter)
        return workflow.invoke({"user_query": query, "transactions": transactions or sample_transactions()})

    def build_conversation(self, responses: List[str], classifications: List[RequestClassification]):
        """Workflow com checkpointer, para várias perguntas na mesma conversa."""
        model = FakeClassifierChatModel(responses=responses, classifications=classifications, classification_prompts=[])
        workflow = build_workflow(adapter=LLMAdapter(settings=stub_settings(), chat_model=model), checkpointer=InMemorySaver())
        return workflow, model, {"configurable": {"thread_id": "conversa"}}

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
        # A resposta reprovada sai da conversa; só a aprovada fica registrada
        final_answers = [message.content for message in result["messages"] if isinstance(message, AIMessage) and not message.tool_calls]
        self.assertEqual(final_answers, [result["assistant_response"]])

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
        classification = classify_as(FinancialRequest(intent="query_spending", category="alimentacao"))
        result = self.invoke_with_responses(responses, query="Quanto gastei com alimentação?", classification=classification)

        self.assertEqual([request["intent"] for request in result["tool_requests"]], ["query_spending"])
        expenses = tool_results_by_name(result)["consultar_gastos"]
        self.assertEqual(expenses["filtros"]["categoria"], "alimentacao")
        self.assertEqual(expenses["total_gasto"], 20.0)
        self.assertTrue(result["response_verified"])

    def test_price_variation_route_calls_variacao_preco_item(self) -> None:
        transactions = sample_transactions() + [rice_purchase("ARROZ-1", "2026-10-05T10:00:00", "20.00"), rice_purchase("ARROZ-2", "2026-12-05T10:00:00", "25.00")]
        responses = ["O arroz passou de R$ 20,00 para R$ 25,00, alta de 25%.", '{"satisfied": true, "feedback": ""}']
        classification = classify_as(FinancialRequest(intent="price_variation", item="arroz"))
        result = self.invoke_with_responses(responses, query="O arroz ficou mais caro?", transactions=transactions, classification=classification)

        self.assertEqual([request["intent"] for request in result["tool_requests"]], ["price_variation"])
        variation = tool_results_by_name(result)["variacao_preco_item"]
        self.assertEqual(variation["compras"], 2)
        self.assertEqual(variation["variacao_percentual"], 25.0)
        self.assertTrue(result["response_verified"])

    def test_two_categories_call_consultar_gastos_once_each(self) -> None:
        transactions = sample_transactions() + [build_expense("UBER-1", "2026-12-03T08:00:00", "transporte", "30.00")]
        classification = classify_as(
            FinancialRequest(intent="query_spending", category="alimentacao"),
            FinancialRequest(intent="query_spending", category="transporte"),
            FinancialRequest(intent="query_spending", category="alimentacao"),
            FinancialRequest(intent="price_variation"),
        )
        responses = ["Alimentação: R$ 20,00. Transporte: R$ 30,00.", APPROVED]
        result = self.invoke_with_responses(responses, query="Quanto gastei com alimentação e transporte?", transactions=transactions, classification=classification)

        # Repetições e variação de preço sem produto são descartadas
        self.assertEqual([request["arguments"] for request in result["tool_requests"]], [{"categoria": "alimentacao"}, {"categoria": "transporte"}])
        totals = [item["result"]["total_gasto"] for item in get_tool_results(result["messages"])]
        self.assertEqual(totals, [20.0, 30.0])
        self.assertTrue(result["response_verified"])

    def test_classifier_declines_question_unrelated_to_finances(self) -> None:
        result = self.invoke_with_responses([], query="Qual é o seu signo?", classification=RequestClassification(related_to_finances=False))

        self.assertEqual(result["guard_route"], "off_topic")
        self.assertIn("Posso ajudar com finanças pessoais", result["assistant_response"])
        self.assertEqual(get_tool_results(result["messages"]), [])

    def test_follow_up_question_is_interpreted_with_the_conversation(self) -> None:
        transactions = sample_transactions() + [build_expense("NOV-1", "2026-11-10T12:00:00", "alimentacao", "15.00")]
        workflow, model, config = self.build_conversation(
            ["Em dezembro, R$ 20,00 com alimentação.", APPROVED, "Em novembro, R$ 15,00 com alimentação.", APPROVED],
            [
                classify_as(FinancialRequest(intent="query_spending", category="alimentacao", month="2026-12")),
                classify_as(FinancialRequest(intent="query_spending", category="alimentacao", month="2026-11")),
            ],
        )
        workflow.invoke({"user_query": "Quanto gastei com alimentação em dezembro?", "transactions": transactions}, config)
        result = workflow.invoke({"user_query": "E em novembro?"}, config)

        # A pergunta sem palavra-chave passa pelo guardrail porque a conversa já existe, e o classificador a lê com a conversa
        self.assertEqual(result["guard_route"], "in_scope")
        self.assertIn("Usuário: Quanto gastei com alimentação em dezembro?", model.classification_prompts[1])
        self.assertIn("Assistente: Em dezembro, R$ 20,00 com alimentação.", model.classification_prompts[1])
        self.assertEqual(tool_results_by_name(result)["consultar_gastos"]["total_gasto"], 15.0)

    def test_blocked_question_does_not_return_previous_turn_fields(self) -> None:
        workflow, _, config = self.build_conversation(["Saldo R$ 80,00.", APPROVED], [PLANNING_CLASSIFICATION])
        workflow.invoke({"user_query": "Faça meu planejamento financeiro.", "transactions": sample_transactions()}, config)
        result = workflow.invoke({"user_query": "Qual é a minha senha?"}, config)

        self.assertEqual(result["guard_route"], "blocked_sensitive")
        self.assertEqual(result["tool_requests"], [])
        self.assertEqual(result["verification_attempts"], 0)
        self.assertFalse(result["response_verified"])


if __name__ == "__main__":
    unittest.main()
