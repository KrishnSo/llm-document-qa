from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import json

import numpy as np

from app.core.embedder import normalize_embeddings


@dataclass(frozen=True)
class SearchResult:
    text: str
    metadata: dict[str, Any]
    score: float


class FaissVectorStore:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.index_path = self.index_dir / "index.faiss"
        self.embeddings_path = self.index_dir / "embeddings.npy"
        self.metadata_path = self.index_dir / "metadata.json"

        self._faiss_index = None
        self._matrix: np.ndarray | None = None
        self._texts: list[str] = []
        self._metadata: list[dict[str, Any]] = []
        self._dimension = 0

    @property
    def count(self) -> int:
        return len(self._texts)

    @property
    def is_ready(self) -> bool:
        return self.count > 0 and (self._faiss_index is not None or self._matrix is not None)

    def build(
        self,
        embeddings: np.ndarray,
        texts: Sequence[str],
        metadata: Sequence[dict[str, Any]],
    ) -> None:
        if len(texts) != len(metadata):
            raise ValueError("texts and metadata must have the same length.")

        embeddings = normalize_embeddings(embeddings)
        if len(texts) == 0 or embeddings.size == 0:
            self.clear()
            return
        if embeddings.shape[0] != len(texts):
            raise ValueError("embedding count must match text count.")

        self._dimension = int(embeddings.shape[1])
        self._texts = list(texts)
        self._metadata = [dict(item) for item in metadata]
        self._matrix = embeddings

        faiss = _import_faiss()
        if faiss is None:
            self._faiss_index = None
            return

        index = faiss.IndexFlatIP(self._dimension)
        index.add(embeddings)
        self._faiss_index = index

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)

        if not self.is_ready:
            self.clear()
            return

        if self._matrix is not None:
            np.save(self.embeddings_path, self._matrix)

        if self._faiss_index is not None:
            faiss = _import_faiss()
            if faiss is not None:
                faiss.write_index(self._faiss_index, str(self.index_path))

        payload = {
            "dimension": self._dimension,
            "texts": self._texts,
            "metadata": self._metadata,
        }
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> bool:
        if not self.metadata_path.exists():
            return False

        payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self._dimension = int(payload["dimension"])
        self._texts = list(payload["texts"])
        self._metadata = [dict(item) for item in payload["metadata"]]

        if self.embeddings_path.exists():
            self._matrix = normalize_embeddings(np.load(self.embeddings_path))

        faiss = _import_faiss()
        if faiss is not None and self.index_path.exists():
            self._faiss_index = faiss.read_index(str(self.index_path))
        else:
            self._faiss_index = None

        return self.is_ready

    def clear(self) -> None:
        self._faiss_index = None
        self._matrix = None
        self._texts = []
        self._metadata = []
        self._dimension = 0

        for path in (self.index_path, self.embeddings_path, self.metadata_path):
            if path.exists():
                path.unlink()

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not self.is_ready and not self.load():
            return []

        query = normalize_embeddings(query_embedding)[0].reshape(1, -1)
        limit = min(top_k, self.count)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query, limit)
            pairs = zip(indices[0].tolist(), scores[0].tolist(), strict=False)
        else:
            if self._matrix is None:
                return []
            scores = self._matrix @ query[0]
            ordered = np.argsort(scores)[::-1][:limit]
            pairs = ((int(index), float(scores[index])) for index in ordered)

        results: list[SearchResult] = []
        for index, score in pairs:
            if index < 0 or index >= self.count:
                continue
            results.append(
                SearchResult(
                    text=self._texts[index],
                    metadata=dict(self._metadata[index]),
                    score=float(score),
                )
            )
        return results


def _import_faiss():
    try:
        import faiss
    except Exception:
        return None
    return faiss
