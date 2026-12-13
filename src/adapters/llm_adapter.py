from typing import Mapping, Optional, Type, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config import Settings, get_settings
from src.guardrails import guard_output
from src.utils.messages import extract_text

StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


class LLMAdapter:
    def __init__(self, settings: Optional[Settings] = None, chat_model: Optional[BaseChatModel] = None) -> None:
        self.settings: Settings = settings if settings is not None else get_settings()
        self.chat_model: BaseChatModel = chat_model if chat_model is not None else self.build_chat_model()

    def build_chat_model(self) -> BaseChatModel:
        """Monta o modelo do provedor; Settings já garantiu que as credenciais existem."""
        settings = self.settings
        if settings.llm_provider == "openai_compatible":
            return ChatOpenAI(
                model=settings.openai_model,
                api_key=settings.openai_api_key.get_secret_value(),
                base_url=str(settings.openai_base_url),
                temperature=settings.llm_temperature,
            )
        return ChatGoogleGenerativeAI(
            model=settings.google_model, google_api_key=settings.google_api_key.get_secret_value(), temperature=settings.llm_temperature
        )

    def invoke_prompt(self, prompt: ChatPromptTemplate, values: Mapping[str, object]) -> str:
        prompt_value = prompt.invoke(values)
        response: BaseMessage = self.chat_model.invoke(prompt_value)
        response_text: str = self.extract_text(response.content)
        return guard_output(response_text)

    def invoke_structured(self, prompt: ChatPromptTemplate, values: Mapping[str, object], schema: Type[StructuredOutput]) -> StructuredOutput:
        """Pede ao modelo uma resposta no formato do schema (ex.: a classificação do pedido no workflow)."""
        result = self.chat_model.with_structured_output(schema).invoke(prompt.invoke(values))
        return result if isinstance(result, schema) else schema.model_validate(result)

    extract_text = staticmethod(extract_text)
