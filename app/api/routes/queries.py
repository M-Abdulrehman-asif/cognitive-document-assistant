from models.schemas import QueryRequest, QueryResponse
from services.agent_service import agentic_service
from models.schemas import HealthResponse
from services.vector_service import vector_service
from services.llm_service import llm_service
from fastapi import APIRouter, UploadFile, File, HTTPException
from services.vector_service import vector_service
from utils.parser import parse_pdf, parse_docx
from models.schemas import ProcessingResponse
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
            llm_provider=request.llm_provider
        )
        if not result or result.get("documents_used", 0) == 0:
            return QueryResponse(
                answer="No matching text found in the documents.",
                sources=[],
                processing_time=result.get("processing_time", 0) if result else 0,
                confidence=0.0,
                reasoning_chain=[],
                documents_used=0
            )

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            processing_time=result["processing_time"],
            confidence=result["confidence"],
            reasoning_chain=result.get("reasoning_chain", []),
            documents_used=result.get("documents_used", 0)
        )

    except Exception as e:
        logger.error(f"Agentic query error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/query/debug")
async def query_debug(request: QueryRequest):
    """Debug endpoint to see full agent reasoning process"""
    try:
        result = agentic_service.query(request.question, request.llm_provider)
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

    overall_status = "healthy" if qdrant_status == "healthy" and llm_status == "healthy" else "degraded"

    return HealthResponse(
        status=overall_status,
        qdrant_status=qdrant_status,
        llm_status=llm_status,
        version="1.0.0"
    )


@router.post("/upload", response_model=ProcessingResponse)
async def upload_documents(
        files: list[UploadFile] = File(...)
):
    """Upload and process documents"""
    try:
        texts = []
        metadatas = []
        processed_ids = []

        for file in files:
            file_id = str(uuid.uuid4())
            processed_ids.append(file_id)

            try:
                if file.content_type == "application/pdf":
                    text = parse_pdf(file.file)
                elif file.content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    text = parse_docx(file.file)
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
            vector_service.create_collection(force_recreate=True)

            vector_service.add_documents(texts, metadatas)

            return ProcessingResponse(
                message="Documents processed successfully",
                document_count=len(texts),
                processed_ids=processed_ids
            )
        else:
            raise HTTPException(status_code=400, detail="No valid text extracted from files")

    except Exception as e:
        logger.error(f"Error in document upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))
