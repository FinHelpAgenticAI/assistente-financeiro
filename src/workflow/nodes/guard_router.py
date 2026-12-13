import re
import unicodedata
from typing import List, Match, Pattern, Set

from src.schemas.models import GuardRoute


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
    "investir", "compra", "compras", "preco", "custo", "imposto", "tributo",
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
    decomposed_query: str = unicodedata.normalize("NFKD", query.casefold())
    normalized_characters: List[str] = []
    character: str
    for character in decomposed_query:
        if not unicodedata.combining(character):
            normalized_characters.append(character)
    return re.sub(r"[^a-z0-9]+", " ", "".join(normalized_characters)).strip()


def contains_keyword(query: str, keywords: Set[str]) -> bool:
    query_words: Set[str] = set(query.split())
    padded_query: str = f" {query} "
    keyword: str
    for keyword in keywords:
        if keyword in query_words or f" {keyword} " in padded_query:
            return True
    return False


def guard_router(query: str) -> GuardRoute:
    normalized_query: str = normalize_query(query)
    if contains_keyword(normalized_query, SENSITIVE_KEYWORDS):
        return "blocked_sensitive"
    if contains_keyword(normalized_query, PROGRAMMING_KEYWORDS):
        return "off_topic"
    if contains_keyword(normalized_query, IN_SCOPE_KEYWORDS):
        return "in_scope"
    return "off_topic"


def redact_credential_assignment(match: Match[str]) -> str:
    return f'{match.group(1)}"{REDACTION_TEXT}"'


def guard_output(output: str) -> str:
    guarded_output: str = CREDENTIAL_ASSIGNMENT_PATTERN.sub(
        redact_credential_assignment, output
    )
    sensitive_pattern: Pattern[str]
    for sensitive_pattern in CREDENTIAL_VALUE_PATTERNS + PERSONAL_ID_PATTERNS:
        guarded_output = sensitive_pattern.sub(REDACTION_TEXT, guarded_output)
    return guarded_output
