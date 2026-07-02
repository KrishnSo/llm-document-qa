from app.core.chunker import DocumentChunker


def test_chunker_splits_text_and_adds_metadata() -> None:
    text = (
        "FastAPI serves the document question answering API. "
        "The retriever finds nearby chunks using vector search. "
        "The answer generator stays grounded in the provided context. "
    ) * 4

    chunker = DocumentChunker(chunk_size=120, chunk_overlap=25)
    chunks = chunker.chunk_document(filename="notes.md", text=text)

    assert len(chunks) > 1
    assert chunks[0].metadata["filename"] == "notes.md"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[1].metadata["chunk_index"] == 1
    assert chunks[0].metadata["char_count"] == len(chunks[0].text)
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_chunker_rejects_invalid_overlap() -> None:
    try:
        DocumentChunker(chunk_size=100, chunk_overlap=100)
    except ValueError as exc:
        assert "chunk_overlap" in str(exc)
    else:
        raise AssertionError("Expected invalid overlap to raise ValueError.")
