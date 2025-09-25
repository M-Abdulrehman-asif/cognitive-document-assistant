from core.config import settings
from models.schemas import LLMProvider
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class LLMService:
    def __init__(self):
        self.llm_cache = {}

    def get_llm(self, provider: Optional[LLMProvider] = None):
        provider = provider or LLMProvider(settings.LLM_PROVIDER)

        if provider in self.llm_cache:
            return self.llm_cache[provider]

        try:

            if provider == LLMProvider.OPENAI:
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(
                    model=settings.OPENAI_MODEL,
                    api_key=settings.OPENAI_API_KEY,
                    temperature=0
                )
            elif provider == LLMProvider.GEMINI:
                from langchain_google_genai import ChatGoogleGenerativeAI
                llm = ChatGoogleGenerativeAI(
                    model=settings.GEMINI_MODEL,
                    google_api_key=settings.GEMINI_API_KEY,
                    temperature=0
                )
            elif provider == LLMProvider.GROQ:
                from langchain_groq import ChatGroq
                llm = ChatGroq(
                    model_name=settings.GROQ_MODEL,
                    api_key=settings.GROQ_API_KEY,
                    temperature=0
                )
            elif provider == LLMProvider.ANTHROPIC:
                from langchain_anthropic import ChatAnthropic
                llm = ChatAnthropic(
                    model=settings.ANTHROPIC_MODEL,
                    api_key=settings.ANTHROPIC_API_KEY,
                    temperature=0
                )
            else:
                raise ValueError(f"Unsupported LLM provider: {provider}")

            self.llm_cache[provider] = llm
            return llm

        except ImportError as e:
            logger.error(f"Missing dependency for {provider}: {e}")
            raise
        except Exception as e:
            logger.error(f"Error creating LLM for {provider}: {e}")
            raise


llm_service = LLMService()