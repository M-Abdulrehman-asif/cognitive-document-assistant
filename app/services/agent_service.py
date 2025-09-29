from agents.graph import AgenticRAGGraph
from models.schemas import LLMProvider, EmbeddingProvider
import logging
import time

logger = logging.getLogger(__name__)

class AgenticRAGService:
    def __init__(self):
        self.llm_provider = None

    def query(self, question: str, llm_provider: LLMProvider = None, embedding_provider: EmbeddingProvider = None) -> dict:
        """Execute agentic RAG query with full reasoning chain"""
        try:
            start_time = time.time()

            response = AgenticRAGGraph.query(question, llm_provider=llm_provider, embedding_provider=embedding_provider)

            response["processing_time"] = round(time.time() - start_time, 2)
            response["llm_provider"] = llm_provider.value if llm_provider else "default"
            response["embedding_provider"] = embedding_provider.value if embedding_provider else "default"

            logger.info(f"Agentic RAG query completed in {response['processing_time']}s using LLM: {llm_provider}, Embedding: {embedding_provider}")
            return response

        except Exception as e:
            logger.error(f"Agentic RAG service error: {e}")
            return {
                "answer": "I encountered an error while processing your question.",
                "confidence": 0.0,
                "sources": [],
                "reasoning_chain": [f"Service error: {str(e)}"],
                "processing_time": 0.0,
                "llm_provider": llm_provider.value if llm_provider else "default",
                "embedding_provider": embedding_provider.value if embedding_provider else "default",
                "error": str(e)
            }

agentic_service = AgenticRAGService()