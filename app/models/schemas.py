from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from enum import Enum
from core.config import LLMProvider, EmbeddingProvider

class LLMProvider(str, Enum):
    OPENAI = "openai"
    GEMINI = "gemini"
    GROQ = "groq"
    ANTHROPIC = "anthropic"
    NTHROPIC = "anthropic"
    OLLAMA = "ollama"
    AZURE_OPENAI = "azure_openai"
    COHERE = "cohere"
    HUGGINGFACE = "huggingface"
    TOGETHER = "together"
    MISTRAL = "mistral"


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    PPTX = "pptx"
    HTML = "html"
    MD = "md"

class DocumentUpload(BaseModel):
    filename: str
    content_type: str
    file_size: int

class QueryRequest(BaseModel):
    question: str
    llm_provider: Optional[LLMProvider] = None
    embedding_provider: Optional[EmbeddingProvider] = None
    document_types: Optional[List[DocumentType]] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    processing_time: float
    confidence: float
    reasoning_chain: List[str]
    documents_used: int
    llm_provider: str
    embedding_provider: str

class HealthResponse(BaseModel):
    status: str
    qdrant_status: str
    llm_status: str
    embedding_status: str
    version: str

class ProcessingResponse(BaseModel):
    message: str
    document_count: int
    processed_ids: List[str]
    embedding_provider: str

class ModelConfig(BaseModel):
    llm_providers: List[str]
    embedding_providers: List[str]
    document_types: List[str]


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
    COHERE_EMBED = "cohere-embed"
