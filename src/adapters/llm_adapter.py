from typing import List, Mapping, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from src.config import Settings, get_settings
from src.workflow.nodes.guard_router import guard_output


class LLMAdapter:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        chat_model: Optional[BaseChatModel] = None,
    ) -> None:
        self.settings: Settings = settings if settings is not None else get_settings()
        self.chat_model: BaseChatModel = (
            chat_model
            if chat_model is not None
            else self.build_chat_model()
        )

    def build_chat_model(self) -> BaseChatModel:
        if self.settings.llm_provider == "openai_compatible":
            api_key: Optional[str] = (
                self.settings.openai_api_key.get_secret_value()
                if self.settings.openai_api_key is not None
                else None
            )
            base_url: Optional[str] = (
                str(self.settings.openai_base_url)
                if self.settings.openai_base_url is not None
                else None
            )
            model_name: Optional[str] = self.settings.openai_model
            if not api_key or not base_url or not model_name:
                raise ValueError(
                    "OpenAI-compatible provider requires OPENAI_API_KEY, "
                    "OPENAI_BASE_URL, and OPENAI_MODEL."
                )
            return ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=self.settings.llm_temperature,
            )

        api_key = (
            self.settings.google_api_key.get_secret_value()
            if self.settings.google_api_key is not None
            else None
        )
        model_name = self.settings.google_model
        if not api_key or not model_name:
            raise ValueError(
                "Google GenAI provider requires GOOGLE_API_KEY and GOOGLE_MODEL."
            )
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=self.settings.llm_temperature,
        )

    def invoke_prompt(
        self,
        prompt: ChatPromptTemplate,
        values: Mapping[str, object],
    ) -> str:
        prompt_value = prompt.invoke(values)
        response: BaseMessage = self.chat_model.invoke(prompt_value)
        response_text: str = self.extract_text(response.content)
        return guard_output(response_text)

    @staticmethod
    def extract_text(content: object) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list):
            raise TypeError("The chat model returned unsupported content.")

        text_blocks: List[str] = []
        block: object
        for block in content:
            if isinstance(block, str):
                text_blocks.append(block)
                continue
            if not isinstance(block, dict):
                raise TypeError("The chat model returned an unsupported content block.")

            block_type: object = block.get("type")
            block_text: object = block.get("text")
            if block_type in ("text", "output_text") or block_type is None:
                if not isinstance(block_text, str):
                    raise TypeError(
                        "The chat model returned a text block without text."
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
                    "The chat model returned an unsupported content block type."
                )

        response_text: str = "\n".join(text_blocks).strip()
        if not response_text:
            raise TypeError("The chat model returned no text content.")
        return response_text
