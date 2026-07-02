from pathlib import Path
from typing import Protocol, Sequence
import os

import numpy as np


class Embedder(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        ...

    def embed_query(self, text: str) -> np.ndarray:
        ...


class LocalSentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        cache_dir: Path | None = None,
        allow_model_download: bool = False,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.allow_model_download = allow_model_download
        self._model = None

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._load_model()
        try:
            embeddings = model.encode(
                list(texts),
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        except TypeError:
            embeddings = model.encode(
                list(texts),
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        return normalize_embeddings(embeddings)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for local embeddings. "
                "Install requirements.txt before running ingestion or search."
            ) from exc

        kwargs: dict[str, str] = {}
        if self.cache_dir is not None:
            kwargs["cache_folder"] = str(self.cache_dir)

        if not self.allow_model_download:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=not self.allow_model_download,
                **kwargs,
            )
        except TypeError:
            self._model = SentenceTransformer(self.model_name, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                "Could not load the local Sentence Transformers model. "
                f"Model: {self.model_name}. "
                "By default this app does not download models at runtime. "
                "Use a local cache/path or explicitly set RAG_ALLOW_MODEL_DOWNLOAD=true."
            ) from exc

        return self._model


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    array = np.asarray(embeddings, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return array / norms
