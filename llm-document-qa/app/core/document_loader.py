from dataclasses import dataclass
from pathlib import Path
import re


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class LoadedDocument:
    filename: str
    text: str


class DocumentLoader:
    def __init__(self, documents_dir: Path):
        self.documents_dir = documents_dir

    def load_documents(self) -> list[LoadedDocument]:
        if not self.documents_dir.exists():
            return []

        documents: list[LoadedDocument] = []
        for path in sorted(self.documents_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            text = self._read_file(path)
            cleaned = clean_text(text)
            if cleaned:
                documents.append(LoadedDocument(filename=path.name, text=cleaned))

        return documents

    def _read_file(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        if suffix == ".pdf":
            return self._read_pdf(path)
        raise ValueError(f"Unsupported document type: {path.suffix}")

    def _read_pdf(self, path: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF ingestion requires pypdf to be installed.") from exc

        reader = PdfReader(str(path))
        page_text = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(page_text)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines: list[str] = []
    blank_seen = False
    for line in text.split("\n"):
        normalized = re.sub(r"[ \t]+", " ", line).strip()
        if not normalized:
            if not blank_seen:
                cleaned_lines.append("")
            blank_seen = True
            continue

        cleaned_lines.append(normalized)
        blank_seen = False

    return "\n".join(cleaned_lines).strip()
