import re
import unicodedata
from typing import List, Literal, Set


GuardRoute = Literal["in_scope", "blocked_sensitive", "off_topic"]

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
}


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
