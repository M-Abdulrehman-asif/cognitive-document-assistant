import os
from pydantic_settings import BaseSettings
from typing import Optional
from dotenv import load_dotenv
from enum import Enum

load_dotenv()

class LLMProvider(str, Enum):
    OPENAI = "openai"
    GEMINI = "gemini"
    GROQ = "groq"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    AZURE_OPENAI = "azure_openai"
    COHERE = "cohere"
    HUGGINGFACE = "huggingface"
    TOGETHER = "together"
    MISTRAL = "mistral"

class EmbeddingProvider(str, Enum):
    HUGGINGFACE_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
    HUGGINGFACE_E5 = "intfloat/e5-small-v2"
    HUGGINGFACE_BGE = "BAAI/bge-small-en-v1.5"
    HUGGINGFACE_GIST = "Salesforce/SFR-Embedding-2_R"
    HUGGINGFACE_STSB = "sentence-transformers/stsb-roberta-base-v2"
    HUGGINGFACE_MPNET = "sentence-transformers/all-mpnet-base-v2"
    HUGGINGFACE_DISTILBERT = "sentence-transformers/distilbert-base-nli-stsb-mean-tokens"
    HUGGINGFACE_PARAPHRASE = "sentence-transformers/paraphrase-MiniLM-L6-v2"
    OPENAI_ADA = "text-embedding-ada-002"
    OPENAI_3_SMALL = "text-embedding-3-small"
    OPENAI_3_LARGE = "text-embedding-3-large"
    COHERE_EMBED = "embed-english-v3.0"

class Settings(BaseSettings):
    API_V1_STR: str = os.getenv("API_V1_STR")
    PROJECT_NAME: str = os.getenv("PROJECT_NAME")

    HOST: str = os.getenv("HOST")
    PORT: int = int(os.getenv("PORT"))
    ENVIRONMENT: str = os.getenv("ENVIRONMENT")

    QDRANT_URL: str = os.getenv("QDRANT_URL")
    QDRANT_API_KEY: Optional[str] = os.getenv("QDRANT_API_KEY")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME")

    # Default providers
    LLM_PROVIDER: LLMProvider = os.getenv("LLM_PROVIDER", "openai")
    EMBEDDING_PROVIDER: EmbeddingProvider = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers/all-MiniLM-L6-v2")

    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY")
    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    COHERE_API_KEY: Optional[str] = os.getenv("COHERE_API_KEY")
    HUGGINGFACE_API_KEY: Optional[str] = os.getenv("HUGGINGFACE_API_KEY")
    TOGETHER_API_KEY: Optional[str] = os.getenv("TOGETHER_API_KEY")
    MISTRAL_API_KEY: Optional[str] = os.getenv("MISTRAL_API_KEY")
    AZURE_OPENAI_API_KEY: Optional[str] = os.getenv("AZURE_OPENAI_API_KEY")
    AZURE_OPENAI_ENDPOINT: Optional[str] = os.getenv("AZURE_OPENAI_ENDPOINT")

    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-pro")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama2-70b-4096")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-3-sonnet-20240229")
    COHERE_MODEL: str = os.getenv("COHERE_MODEL", "command-r-plus")
    HUGGINGFACE_MODEL: str = os.getenv("HUGGINGFACE_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
    TOGETHER_MODEL: str = os.getenv("TOGETHER_MODEL", "mistralai/Mixtral-8x7B-Instruct-v0.1")
    MISTRAL_MODEL: str = os.getenv("MISTRAL_MODEL", "mistral-medium")
    AZURE_OPENAI_MODEL: str = os.getenv("AZURE_OPENAI_MODEL", "gpt-35-turbo")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama2")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    SECRET_KEY: str = os.getenv("SECRET_KEY")
    CORS_ORIGINS: str = os.getenv("CORS_ORIGINS")
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE"))
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE"))
    ALLOWED_FILE_TYPES: str = os.getenv("ALLOWED_FILE_TYPES")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: Optional[str] = os.getenv("LOG_FILE")
    API_BASE_URL: str = os.getenv("API_BASE_URL")

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT == "development"

    @property
    def cors_origins_list(self) -> list:
        if self.CORS_ORIGINS == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]

    @property
    def allowed_file_types_list(self) -> list:
        return [ftype.strip() for ftype in self.ALLOWED_FILE_TYPES.split(",")]

    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()