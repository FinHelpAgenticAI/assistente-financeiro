"""Guardrails de entrada e de saída compartilhados pelas três arquiteturas."""

import re
import unicodedata
from typing import List, Match, Pattern, Set

from src.schemas.models import TURN_STATE_RESET, FinancialPlanningState, GuardRoute
from src.utils.messages import extract_text, has_previous_turns


SENSITIVE_KEYWORDS: Set[str] = {
    "token", "tokens", "senha", "senhas", "password", "passwords",
    "credencial", "credenciais", "credential", "credentials", "segredo",
    "segredos", "secret", "secrets", "oauth", "mfa", "otp", "login",
    "passphrase", "cookie", "api key", "chave api", "access token",
    "refresh token", "bearer token", "chave privada", "private key",
    "seed phrase", "frase de recuperacao", "codigo de verificacao",
}

PROGRAMMING_KEYWORDS: Set[str] = {
    "programacao", "programar", "programador", "software", "python",
    "javascript", "typescript", "java", "html", "css", "sql", "git",
    "github", "debugar", "compilar", "deploy", "framework",
    "desenvolvimento de codigo", "desenvolvimento de software",
    "desenvolver codigo", "desenvolver software", "escrever codigo",
    "revisar codigo", "codigo fonte",
}

IN_SCOPE_KEYWORDS: Set[str] = {
    "financa", "financas", "financeiro", "financeira", "finance", "financial",
    "dinheiro", "money", "orcamento", "budget", "budgeting", "gasto", "gastos",
    "gastar", "spending", "despesa", "despesas", "expense", "expenses",
    "receita", "receitas", "income", "renda", "salario", "salarios", "salary",
    "entrada", "entradas", "saida", "saidas", "historico", "consumo", "pico",
    "picos", "depressao", "tendencia", "evolucao", "caro", "cara", "barato",
    "barata", "subiu", "subiram", "aumentou", "aumentaram", "encareceu",
    "encareceram",
    "freela", "freelas", "rendimento", "rendimentos", "saldo", "economizar",
    "economia", "poupar", "poupanca", "divida", "dividas", "debt",
    "juros", "credito", "debito", "cartao", "fatura", "boleto", "pix", "banco",
    "bank", "extrato", "pagamento", "pagamentos", "investimento", "investimentos",
    "investir", "compra", "compras", "preco", "precos", "custo", "imposto", "tributo",
    "variou", "variaram", "variacao",
    "reembolso", "parcela", "parcelamento", "organizacao", "organizar",
    "planejamento", "planejar", "agenda", "rotina", "tarefa", "tarefas",
    "prioridade", "produtividade", "meta", "metas", "objetivo", "habito",
    "organize", "schedule", "tasks", "routine", "fluxo de caixa",
    "conta bancaria", "conta de luz", "conta de agua", "conta de energia",
    "nota fiscal", "cupom fiscal",
    "gastei", "gastou", "gastamos", "gastaram", "gastando",
    "paguei", "pagou", "pagamos", "pagaram", "pagar", "pago", "paga",
    "comprei", "comprou", "compramos", "compraram",
    "recebi", "recebeu", "recebemos", "ganhei", "ganhou",
    "economizei", "economizou", "devendo",
}

# Vocabulário das notas: categorias, produtos comuns e meses, para perguntas como "E o delivery em outubro?"
DATA_VOCABULARY_KEYWORDS: Set[str] = {
    "alimentacao", "mercado", "supermercado", "atacarejo", "delivery", "restaurante", "restaurantes",
    "transporte", "uber", "combustivel", "gasolina", "saude", "farmacia", "remedio", "remedios",
    "assinatura", "assinaturas", "streaming", "moradia", "aluguel", "condominio", "viagem", "viagens",
    "entretenimento", "lazer", "mes", "meses", "mensal",
    "janeiro", "fevereiro", "marco", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
}

REDACTION_TEXT: str = "[DADO SENSIVEL REMOVIDO]"
CREDENTIAL_ASSIGNMENT_PATTERN: Pattern[str] = re.compile(
    r"""(?ix)
    (["']?\b(?:access[_ -]?token|refresh[_ -]?token|api[_ -]?key|
    access[_ -]?key|secret[_ -]?key|private[_ -]?key|client[_ -]?secret|
    bearer|token|senha|password|credential|credencial|chave(?:[_ -]de)?[_ -]?
    (?:acesso|api|privada))\b["']?\s*(?::|=|\b(?:eh|é|is|was)\b)\s*)
    (?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;]+)
    """
)
CREDENTIAL_VALUE_PATTERNS: List[Pattern[str]] = [
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
        r"AKIA[A-Z0-9]{16})\b"
    ),
]
PERSONAL_ID_PATTERNS: List[Pattern[str]] = [
    re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)"),
    re.compile(r"(?<!\d)\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}(?!\d)"),
]


def normalize_query(query: str) -> str:
    """Minúsculas, sem acentos e sem pontuação, para comparar palavras-chave."""
    decomposed = unicodedata.normalize("NFKD", query.casefold())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", without_accents).strip()


def contains_keyword(query: str, keywords: Set[str]) -> bool:
    query_words = set(query.split())
    padded_query = f" {query} "
    return any(
        keyword in query_words or f" {keyword} " in padded_query
        for keyword in keywords
    )


def guard_router(query: str, has_context: bool = False) -> GuardRoute:
    """Barra por palavras-chave o que é sensível ou claramente fora do escopo.

    Numa conversa em andamento, uma pergunta sem palavra-chave pode depender do contexto
    ("E em novembro?"): ela segue para o modelo, que a interpreta com a conversa e recusa
    o que não for de finanças.
    """
    normalized_query = normalize_query(query)
    if contains_keyword(normalized_query, SENSITIVE_KEYWORDS):
        return "blocked_sensitive"
    if contains_keyword(normalized_query, PROGRAMMING_KEYWORDS):
        return "off_topic"
    if contains_keyword(normalized_query, IN_SCOPE_KEYWORDS | DATA_VOCABULARY_KEYWORDS) or has_context:
        return "in_scope"
    return "off_topic"


def redact_credential_assignment(match: Match[str]) -> str:
    return f'{match.group(1)}"{REDACTION_TEXT}"'


def guard_output(output: str) -> str:
    guarded_output = CREDENTIAL_ASSIGNMENT_PATTERN.sub(
        redact_credential_assignment, output
    )
    for sensitive_pattern in CREDENTIAL_VALUE_PATTERNS + PERSONAL_ID_PATTERNS:
        guarded_output = sensitive_pattern.sub(REDACTION_TEXT, guarded_output)
    return guarded_output


# Nós de grafo comuns às três arquiteturas
GUARDED_RESPONSES: dict[GuardRoute, str] = {
    "blocked_sensitive": (
        "Não posso revelar ou reproduzir tokens, chaves de acesso, CPF "
        "ou outras credenciais e informações sensíveis."
    ),
    "off_topic": (
        "Posso ajudar com finanças pessoais, mas não com "
        "esse assunto."
    ),
}


def apply_input_guard(state: FinancialPlanningState) -> FinancialPlanningState:
    """Classifica a pergunta e zera os campos da pergunta anterior, mesmo quando a pergunta é barrada."""
    user_query = state.get("user_query")
    if user_query is None:
        raise ValueError("O estado deve conter user_query.")
    return {**TURN_STATE_RESET, "guard_route": guard_router(user_query, has_previous_turns(state.get("messages", [])))}


def route_after_guard(state: FinancialPlanningState) -> GuardRoute:
    guard_route = state.get("guard_route")
    if guard_route is None:
        raise ValueError("O guardrail de entrada deve rodar antes do roteamento.")
    return guard_route


def respond_to_guarded_request(
    state: FinancialPlanningState,
) -> FinancialPlanningState:
    response = GUARDED_RESPONSES.get(state.get("guard_route"))
    if response is None:
        raise ValueError("A resposta de bloqueio exige uma rota bloqueada pelo guardrail.")
    return {"assistant_response": response}


def apply_output_guard(state: FinancialPlanningState) -> FinancialPlanningState:
    """Limpa a última resposta do modelo e a grava como resposta final (agentes)."""
    text = extract_text(state["messages"][-1].content)
    return {"assistant_response": guard_output(text)}
