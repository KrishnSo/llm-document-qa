from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import get_settings
from app.core.rag_pipeline import RAGPipeline
from app.models.schemas import AskRequest, AskResponse, HealthResponse, IngestResponse

router = APIRouter()


@lru_cache
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(get_settings())


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(status="ok", service=settings.app_name)


@router.post("/ingest", response_model=IngestResponse)
def ingest(pipeline: RAGPipeline = Depends(get_pipeline)) -> IngestResponse:
    try:
        stats = pipeline.ingest_documents()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(**stats)


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> AskResponse:
    try:
        result = pipeline.ask(question=request.question, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AskResponse(**result)
