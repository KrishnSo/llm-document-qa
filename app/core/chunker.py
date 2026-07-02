from dataclasses import dataclass
from typing import Any, Iterable

from app.core.document_loader import LoadedDocument


@dataclass(frozen=True)
class TextChunk:
    text: str
    metadata: dict[str, Any]


class DocumentChunker:
    def __init__(self, chunk_size: int = 900, chunk_overlap: int = 150):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents: Iterable[LoadedDocument]) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        for document in documents:
            chunks.extend(self.chunk_document(document.filename, document.text))
        return chunks

    def chunk_document(self, filename: str, text: str) -> list[TextChunk]:
        text = text.strip()
        if not text:
            return []

        chunks: list[TextChunk] = []
        start = 0
        chunk_index = 0

        while start < len(text):
            hard_end = min(start + self.chunk_size, len(text))
            end = self._choose_split_point(text, start, hard_end)
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        metadata={
                            "filename": filename,
                            "chunk_index": chunk_index,
                            "char_count": len(chunk_text),
                        },
                    )
                )
                chunk_index += 1

            if hard_end >= len(text):
                break

            next_start = max(end - self.chunk_overlap, start + 1)
            while next_start < len(text) and text[next_start].isspace():
                next_start += 1
            start = next_start

        return chunks

    def _choose_split_point(self, text: str, start: int, hard_end: int) -> int:
        if hard_end >= len(text):
            return hard_end

        window = text[start:hard_end]
        min_soft_position = int(self.chunk_size * 0.45)
        candidates = [
            window.rfind("\n\n"),
            window.rfind("\n"),
            window.rfind(". "),
            window.rfind(" "),
        ]
        best = max(candidates)

        if best >= min_soft_position:
            return start + best + 1
        return hard_end
