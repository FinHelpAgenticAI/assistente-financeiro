"""Leitura das mensagens do grafo: texto das respostas do modelo, resultados das ferramentas e conversa anterior."""

from typing import List, Optional, Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from src.schemas.models import ToolResult


def extract_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        raise TypeError("O modelo de chat retornou um conteúdo não suportado.")

    text_blocks: List[str] = []
    block: object
    for block in content:
        if isinstance(block, str):
            text_blocks.append(block)
            continue
        if not isinstance(block, dict):
            raise TypeError("O modelo de chat retornou um bloco de conteúdo não suportado.")

        block_type: object = block.get("type")
        block_text: object = block.get("text")
        if block_type in ("text", "output_text") or block_type is None:
            if not isinstance(block_text, str):
                raise TypeError(
                    "O modelo de chat retornou um bloco de texto sem conteúdo textual."
                )
            text_blocks.append(block_text)
        elif isinstance(block_type, str) and block_type in {
            "image",
            "image_url",
            "input_audio",
            "output_audio",
            "audio",
            "video",
            "file",
        }:
            continue
        else:
            raise TypeError(
                "O modelo de chat retornou um tipo de bloco de conteúdo não suportado."
            )

    response_text: str = "\n".join(text_blocks).strip()
    if not response_text:
        raise TypeError("O modelo de chat não retornou conteúdo de texto.")
    return response_text


def get_tool_results(messages: Sequence[AnyMessage]) -> List[ToolResult]:
    """Resultados das ferramentas chamadas desde a última pergunta do usuário (HumanMessage), em ordem"""
    results: List[ToolResult] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and isinstance(message.artifact, dict):
            results.insert(0, {"tool": message.name, "result": message.artifact})
        elif isinstance(message, ToolMessage) and isinstance(message.artifact, list):
            results[:0] = message.artifact
    return results


def has_previous_turns(messages: Sequence[AnyMessage]) -> bool:
    """Se a conversa já tem pergunta aceita: só perguntas que passam pelo guardrail entram nas mensagens."""
    return any(isinstance(message, HumanMessage) for message in messages)


def describe_conversation_message(message: AnyMessage) -> Optional[str]:
    """Linha da conversa para uma pergunta ou uma resposta final; chamadas e resultados de ferramentas ficam de fora."""
    if isinstance(message, HumanMessage):
        return f"Usuário: {extract_text(message.content)}"
    if isinstance(message, AIMessage) and not message.tool_calls and message.content:
        return f"Assistente: {extract_text(message.content)}"
    return None


def format_conversation(messages: Sequence[AnyMessage], max_messages: int = 6) -> str:
    """Perguntas e respostas anteriores à pergunta atual, em texto, para o modelo interpretar referências como "e em novembro?"."""
    current_question = max((index for index, message in enumerate(messages) if isinstance(message, HumanMessage)), default=0)
    lines = [line for line in map(describe_conversation_message, messages[:current_question]) if line]
    return "\n".join(lines[-max_messages:]) or "(sem conversa anterior)"
