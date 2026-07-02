from typing import Any

from app.core.answer_generator import LocalAnswerGenerator, UNKNOWN_ANSWER
from app.core.chunker import DocumentChunker
from app.core.config import Settings
from app.core.document_loader import DocumentLoader
from app.core.embedder import Embedder, LocalSentenceTransformerEmbedder
from app.core.vector_store import FaissVectorStore, SearchResult


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        vector_store: FaissVectorStore | None = None,
        answer_generator: LocalAnswerGenerator | None = None,
    ):
        self.settings = settings
        self.loader = DocumentLoader(settings.documents_dir)
        self.chunker = DocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.embedder = embedder or LocalSentenceTransformerEmbedder(
            model_name=settings.model_name,
            batch_size=settings.embedding_batch_size,
            cache_dir=settings.model_cache_dir,
            allow_model_download=settings.allow_model_download,
        )
        self.vector_store = vector_store or FaissVectorStore(settings.vector_store_dir)
        self.answer_generator = answer_generator or LocalAnswerGenerator(
            min_similarity_score=settings.min_similarity_score
        )

    def ingest_documents(self) -> dict[str, Any]:
        documents = self.loader.load_documents()
        chunks = self.chunker.chunk_documents(documents)

        if not chunks:
            self.vector_store.clear()
            return {
                "document_count": len(documents),
                "chunk_count": 0,
                "index_path": str(self.settings.vector_store_dir),
            }

        texts = [chunk.text for chunk in chunks]
        metadata = [chunk.metadata for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)

        self.vector_store.build(embeddings=embeddings, texts=texts, metadata=metadata)
        self.vector_store.save()

        return {
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "index_path": str(self.settings.vector_store_dir),
        }

    def retrieve(self, question: str, top_k: int) -> list[SearchResult]:
        if not question.strip():
            raise ValueError("question cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not self.vector_store.is_ready and not self.vector_store.load():
            return []

        query_embedding = self.embedder.embed_query(question)
        return self.vector_store.search(query_embedding=query_embedding, top_k=top_k)

    def ask(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        requested_top_k = top_k or self.settings.default_top_k
        results = self.retrieve(question=question, top_k=requested_top_k)
        answer = self.answer_generator.generate(question=question, results=results)

        return {
            "answer": answer if results else UNKNOWN_ANSWER,
            "sources": [_source_payload(result) for result in results],
        }


def _source_payload(result: SearchResult) -> dict[str, Any]:
    preview = " ".join(result.text.split())
    if len(preview) > 220:
        preview = preview[:217].rstrip() + "..."

    return {
        "filename": result.metadata.get("filename", "unknown"),
        "chunk_index": int(result.metadata.get("chunk_index", -1)),
        "score": round(float(result.score), 4),
        "preview": preview,
    }
