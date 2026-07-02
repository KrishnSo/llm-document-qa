from dataclasses import dataclass
import re

from app.core.vector_store import SearchResult


UNKNOWN_ANSWER = "I don’t know based on the provided documents."

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


@dataclass(frozen=True)
class CandidateSentence:
    text: str
    citation: str
    score: float
    order: int


class LocalAnswerGenerator:
    def __init__(self, min_similarity_score: float = 0.2, max_sentences: int = 4):
        self.min_similarity_score = min_similarity_score
        self.max_sentences = max_sentences

    def build_grounded_prompt(self, question: str, results: list[SearchResult]) -> str:
        usable_results = [item for item in results if item.score >= self.min_similarity_score]
        context_blocks = []

        for result in usable_results:
            filename = result.metadata.get("filename", "unknown")
            chunk_index = result.metadata.get("chunk_index", "?")
            context_blocks.append(
                f"[{filename}: chunk {chunk_index} | score={result.score:.3f}]\n"
                f"{result.text.strip()}"
            )

        context = "\n\n".join(context_blocks) if context_blocks else "No usable context."
        return (
            "Answer the question using only the provided context.\n"
            "Cite filenames and chunk indexes when making claims.\n\n"
            f"Question:\n{question.strip()}\n\n"
            f"Context:\n{context}"
        )

    def generate(self, question: str, results: list[SearchResult]) -> str:
        usable_results = [item for item in results if item.score >= self.min_similarity_score]
        if not usable_results:
            return UNKNOWN_ANSWER

        question_terms = _terms(question)
        candidates: list[CandidateSentence] = []

        order = 0
        for result in usable_results:
            citation = _citation(result)
            for sentence in _sentences(result.text):
                sentence_terms = _terms(sentence)
                lexical_overlap = len(question_terms & sentence_terms)
                score = result.score + (lexical_overlap * 0.1)
                candidates.append(
                    CandidateSentence(
                        text=_trim_sentence(sentence),
                        citation=citation,
                        score=score,
                        order=order,
                    )
                )
                order += 1

        if not candidates:
            return UNKNOWN_ANSWER

        selected = sorted(candidates, key=lambda item: (-item.score, item.order))[
            : self.max_sentences
        ]
        selected = sorted(selected, key=lambda item: item.order)

        lines = ["Based on the provided documents:"]
        for candidate in selected:
            lines.append(f"- {candidate.text} {candidate.citation}")
        return "\n".join(lines)


def _citation(result: SearchResult) -> str:
    filename = result.metadata.get("filename", "unknown")
    chunk_index = result.metadata.get("chunk_index", "?")
    return f"[{filename}: chunk {chunk_index}]"


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", text.lower())
    return {word for word in words if word not in STOPWORDS and len(word) > 2}


def _sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    pieces = re.split(r"(?<=[.!?])\s+", normalized)
    return [piece.strip() for piece in pieces if piece.strip()]


def _trim_sentence(sentence: str, max_chars: int = 320) -> str:
    sentence = sentence.strip()
    if len(sentence) > max_chars:
        sentence = sentence[: max_chars - 3].rstrip() + "..."
    if sentence[-1] not in ".!?":
        sentence += "."
    return sentence
