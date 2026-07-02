from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.rag_pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    pipeline = RAGPipeline(get_settings())
    stats = pipeline.ingest_documents()
    print(
        "Ingested "
        f"{stats['document_count']} documents into "
        f"{stats['chunk_count']} chunks. "
        f"Index: {stats['index_path']}"
    )


if __name__ == "__main__":
    main()
