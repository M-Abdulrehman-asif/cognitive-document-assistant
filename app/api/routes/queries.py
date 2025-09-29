from models.schemas import QueryRequest, QueryResponse, HealthResponse, ProcessingResponse, ModelConfig
from models.schemas import LLMProvider, EmbeddingProvider, DocumentType
from services.agent_service import agentic_service
from services.vector_service import vector_service
from services.llm_service import llm_service
from fastapi import APIRouter, UploadFile, File, HTTPException
from utils.parser import parse_pdf, parse_docx, parse_txt, parse_pptx, parse_html, parse_markdown
import uuid
import logging

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Agentic RAG query endpoint with multi-step reasoning"""
    try:
        result = agentic_service.query(
            question=request.question,
            llm_provider=request.llm_provider,
            embedding_provider=request.embedding_provider
        )
        if not result or result.get("documents_used", 0) == 0:
            return QueryResponse(
                answer="No matching text found in the documents.",
                sources=[],
                processing_time=result.get("processing_time", 0) if result else 0,
                confidence=0.0,
                reasoning_chain=[],
                documents_used=0,
                llm_provider=request.llm_provider.value if request.llm_provider else "default",
                embedding_provider=request.embedding_provider.value if request.embedding_provider else "default"
            )

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            processing_time=result["processing_time"],
            confidence=result["confidence"],
            reasoning_chain=result.get("reasoning_chain", []),
            documents_used=result.get("documents_used", 0),
            llm_provider=result["llm_provider"],
            embedding_provider=result["embedding_provider"]
        )

    except Exception as e:
        logger.error(f"Agentic query error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/query/debug")
async def query_debug(request: QueryRequest):
    """Debug endpoint to see full agent reasoning process"""
    try:
        result = agentic_service.query(
            question=request.question,
            llm_provider=request.llm_provider,
            embedding_provider=request.embedding_provider
        )
        return result

    except Exception as e:
        logger.error(f"Debug query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        vector_service.client.get_collections()
        qdrant_status = "healthy"
    except:
        qdrant_status = "unhealthy"

    try:
        llm_service.get_llm()
        llm_status = "healthy"
    except:
        llm_status = "unhealthy"

    try:
        vector_service.get_embeddings()
        embedding_status = "healthy"
    except:
        embedding_status = "unhealthy"

    overall_status = "healthy" if all([
        qdrant_status == "healthy",
        llm_status == "healthy",
        embedding_status == "healthy"
    ]) else "degraded"

    return HealthResponse(
        status=overall_status,
        qdrant_status=qdrant_status,
        llm_status=llm_status,
        embedding_status=embedding_status,
        version="1.0.0"
    )


@router.post("/upload", response_model=ProcessingResponse)
async def upload_documents(
        files: list[UploadFile] = File(...),
        embedding_provider: EmbeddingProvider = None
):
    """Upload and process documents with specified embedding provider"""
    try:
        texts = []
        metadatas = []
        processed_ids = []

        for file in files:
            file_id = str(uuid.uuid4())
            processed_ids.append(file_id)

            try:
                content = await file.read()

                if file.content_type == "application/pdf":
                    text = parse_pdf(content)
                elif file.content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    text = parse_docx(content)
                elif file.content_type == "text/plain":
                    text = parse_txt(content)
                elif file.content_type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
                    text = parse_pptx(content)
                elif file.content_type == "text/html":
                    text = parse_html(content)
                elif file.content_type == "text/markdown":
                    text = parse_markdown(content)
                else:
                    continue

                if text and text.strip():
                    texts.append(text)
                    metadatas.append({
                        "filename": file.filename,
                        "file_id": file_id,
                        "content_type": file.content_type
                    })

            except Exception as e:
                logger.error(f"Error processing {file.filename}: {e}")
                continue

        if texts:
            vector_service.create_collection(force_recreate=True, embedding_provider=embedding_provider)
            vector_service.add_documents(texts, metadatas, embedding_provider)

            return ProcessingResponse(
                message="Documents processed successfully",
                document_count=len(texts),
                processed_ids=processed_ids,
                embedding_provider=embedding_provider.value if embedding_provider else "default"
            )
        else:
            raise HTTPException(status_code=400, detail="No valid text extracted from files")

    except Exception as e:
        logger.error(f"Error in document upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models", response_model=ModelConfig)
async def get_available_models():
    """Get available models and providers"""
    return ModelConfig(
        llm_providers=[provider.value for provider in llm_service.get_available_providers()],
        embedding_providers=[provider.value for provider in vector_service.get_available_embedding_providers()],
        document_types=[doc_type.value for doc_type in DocumentType]
    )