from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str


class IngestResponse(BaseModel):
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    index_path: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    filename: str
    chunk_index: int
    score: float
    preview: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
