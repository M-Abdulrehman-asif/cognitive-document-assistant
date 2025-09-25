from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from enum import Enum

class LLMProvider(str, Enum):
    OPENAI = "openai"
    GEMINI = "gemini"
    GROQ = "groq"
    ANTHROPIC = "anthropic"

class DocumentUpload(BaseModel):
    filename: str
    content_type: str
    file_size: int

class QueryRequest(BaseModel):
    question: str
    llm_provider: Optional[LLMProvider] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    processing_time: float

class HealthResponse(BaseModel):
    status: str
    qdrant_status: str
    llm_status: str
    version: str

class ProcessingResponse(BaseModel):
    message: str
    document_count: int
    processed_ids: List[str]