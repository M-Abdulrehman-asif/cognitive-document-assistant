import os
from pydantic_settings import BaseSettings
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):

    API_V1_STR: str = os.getenv("API_V1_STR")
    PROJECT_NAME: str = os.getenv("PROJECT_NAME")

    HOST: str = os.getenv("HOST")
    PORT: int = int(os.getenv("PORT"))
    ENVIRONMENT: str = os.getenv("ENVIRONMENT")

    QDRANT_URL: str = os.getenv("QDRANT_URL")
    QDRANT_API_KEY: Optional[str] = os.getenv("QDRANT_API_KEY")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME")

    HUGGING_FACE_MODEL: str = os.getenv("HUGGING_FACE_MODEL")

    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER")

    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL")
    OPENAI_BASE_URL: Optional[str] = os.getenv("OPENAI_BASE_URL")


    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL")

    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL")

    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL")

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
        """Parse CORS origins from comma-separated string"""
        if self.CORS_ORIGINS == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]

    @property
    def allowed_file_types_list(self) -> list:
        """Parse allowed file types from comma-separated string"""
        return [ftype.strip() for ftype in self.ALLOWED_FILE_TYPES.split(",")]

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
