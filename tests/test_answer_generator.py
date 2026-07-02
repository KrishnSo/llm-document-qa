from app.core.answer_generator import LocalAnswerGenerator, UNKNOWN_ANSWER
from app.core.vector_store import SearchResult


def test_local_answer_generator_cites_sources() -> None:
    generator = LocalAnswerGenerator(min_similarity_score=0.2)
    results = [
        SearchResult(
            text="FastAPI serves the REST API. Retrieval supplies document chunks.",
            metadata={"filename": "api.md", "chunk_index": 0},
            score=0.91,
        )
    ]

    answer = generator.generate("How is the API served?", results)

    assert "FastAPI serves the REST API." in answer
    assert "[api.md: chunk 0]" in answer


def test_local_answer_generator_builds_grounded_prompt() -> None:
    generator = LocalAnswerGenerator(min_similarity_score=0.2)
    results = [
        SearchResult(
            text="FastAPI serves the REST API.",
            metadata={"filename": "api.md", "chunk_index": 0},
            score=0.91,
        )
    ]

    prompt = generator.build_grounded_prompt("How is the API served?", results)

    assert "Question:" in prompt
    assert "Context:" in prompt
    assert "[api.md: chunk 0 | score=0.910]" in prompt


def test_local_answer_generator_returns_unknown_for_weak_context() -> None:
    generator = LocalAnswerGenerator(min_similarity_score=0.5)
    results = [
        SearchResult(
            text="This chunk is unrelated.",
            metadata={"filename": "misc.md", "chunk_index": 2},
            score=0.12,
        )
    ]

    assert generator.generate("What does the document say?", results) == UNKNOWN_ANSWER
