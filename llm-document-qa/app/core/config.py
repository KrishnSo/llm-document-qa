from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        extra="ignore",
    )

    app_name: str = "llm-document-qa"
    documents_dir: Path = Field(default=Path("data/documents"))
    vector_store_dir: Path = Field(default=Path("data/vector_store"))

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_cache_dir: Path | None = Field(default=Path("models"))
    allow_model_download: bool = False
    embedding_batch_size: int = Field(default=32, ge=1)

    chunk_size: int = Field(default=900, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    default_top_k: int = Field(default=5, ge=1, le=20)
    min_similarity_score: float = Field(default=0.2, ge=-1.0, le=1.0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
