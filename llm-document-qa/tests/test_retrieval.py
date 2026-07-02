from typing import Sequence

import numpy as np

from app.core.embedder import normalize_embeddings
from app.core.vector_store import FaissVectorStore


class KeywordEmbedder:
    vocabulary = ["api", "fastapi", "retrieval", "documents", "garden"]

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            rows.append([float(lowered.count(word)) for word in self.vocabulary])
        return normalize_embeddings(np.array(rows, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]


def test_vector_store_retrieves_semantically_relevant_chunk(tmp_path) -> None:
    embedder = KeywordEmbedder()
    texts = [
        "FastAPI exposes REST API endpoints for the local RAG system.",
        "Retrieval finds relevant document chunks using vector similarity.",
        "Garden notes about basil, sunlight, and watering.",
    ]
    metadata = [
        {"filename": "api.md", "chunk_index": 0, "char_count": len(texts[0])},
        {"filename": "retrieval.md", "chunk_index": 0, "char_count": len(texts[1])},
        {"filename": "garden.md", "chunk_index": 0, "char_count": len(texts[2])},
    ]

    store = FaissVectorStore(tmp_path)
    store.build(embeddings=embedder.embed_texts(texts), texts=texts, metadata=metadata)
    store.save()

    reloaded = FaissVectorStore(tmp_path)
    assert reloaded.load()

    results = reloaded.search(embedder.embed_query("How is the FastAPI API served?"), top_k=2)

    assert results[0].metadata["filename"] == "api.md"
    assert results[0].score > 0.7
    assert len(results) == 2
