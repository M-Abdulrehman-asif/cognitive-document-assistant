from core.config import settings, LLMProvider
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
            elif provider == LLMProvider.AZURE_OPENAI:
                from langchain_openai import AzureChatOpenAI
                llm = AzureChatOpenAI(
                    azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
                    api_key=settings.AZURE_OPENAI_API_KEY,
                    api_version="2023-12-01-preview",
                    model_name=settings.AZURE_OPENAI_MODEL,
                    temperature=0
                )
            elif provider == LLMProvider.COHERE:
                from langchain_cohere import ChatCohere
                llm = ChatCohere(
                    model=settings.COHERE_MODEL,
                    cohere_api_key=settings.COHERE_API_KEY,
                    temperature=0
                )
            elif provider == LLMProvider.HUGGINGFACE:
                from langchain_huggingface import ChatHuggingFace
                from langchain_huggingface.llms import HuggingFaceEndpoint
                llm = ChatHuggingFace(
                    llm=HuggingFaceEndpoint(
                        repo_id=settings.HUGGINGFACE_MODEL,
                        huggingfacehub_api_token=settings.HUGGINGFACE_API_KEY,
                        temperature=0
                    )
                )
            elif provider == LLMProvider.TOGETHER:
                from langchain_together import Together
                llm = Together(
                    model=settings.TOGETHER_MODEL,
                    together_api_key=settings.TOGETHER_API_KEY,
                    temperature=0
                )
            elif provider == LLMProvider.OLLAMA:
                from langchain_community.llms import Ollama
                llm = Ollama(
                    model=settings.OLLAMA_MODEL,
                    base_url=settings.OLLAMA_BASE_URL,
                    temperature=0
                )
            elif provider == LLMProvider.MISTRAL:
                from langchain_mistralai import ChatMistralAI
                llm = ChatMistralAI(
                    model=settings.MISTRAL_MODEL,
                    mistral_api_key=settings.MISTRAL_API_KEY,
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

    def get_available_providers(self):
        """Get list of available LLM providers based on configuration"""
        available = []
        if settings.OPENAI_API_KEY:
            available.append(LLMProvider.OPENAI)
        if settings.GEMINI_API_KEY:
            available.append(LLMProvider.GEMINI)
        if settings.GROQ_API_KEY:
            available.append(LLMProvider.GROQ)
        if settings.ANTHROPIC_API_KEY:
            available.append(LLMProvider.ANTHROPIC)
        if settings.AZURE_OPENAI_API_KEY and settings.AZURE_OPENAI_ENDPOINT:
            available.append(LLMProvider.AZURE_OPENAI)
        if settings.COHERE_API_KEY:
            available.append(LLMProvider.COHERE)
        if settings.HUGGINGFACE_API_KEY:
            available.append(LLMProvider.HUGGINGFACE)
        if settings.TOGETHER_API_KEY:
            available.append(LLMProvider.TOGETHER)
        if settings.MISTRAL_API_KEY:
            available.append(LLMProvider.MISTRAL)
        # Ollama is always available if local
        available.append(LLMProvider.OLLAMA)

        return available


llm_service = LLMService()