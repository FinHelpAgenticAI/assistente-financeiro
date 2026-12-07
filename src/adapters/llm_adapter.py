from typing import Mapping, Optional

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
        response_content: object = response.content
        if not isinstance(response_content, str):
            raise TypeError("The chat model returned non-text content.")
        return guard_output(response_content)
