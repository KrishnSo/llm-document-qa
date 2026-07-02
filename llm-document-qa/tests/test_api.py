import pytest
from fastapi.testclient import TestClient

from app.api.routes import get_pipeline
from app.main import app


class FakePipeline:
    def ingest_documents(self):
        return {
            "document_count": 1,
            "chunk_count": 2,
            "index_path": "data/vector_store",
        }

    def ask(self, question: str, top_k: int):
        return {
            "answer": "FastAPI serves the REST API. [api.md: chunk 0]",
            "sources": [
                {
                    "filename": "api.md",
                    "chunk_index": 0,
                    "score": 0.88,
                    "preview": "FastAPI serves the REST API.",
                }
            ],
        }


@pytest.fixture()
def client() -> TestClient:
    app.dependency_overrides[get_pipeline] = lambda: FakePipeline()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_endpoint(client: TestClient) -> None:
    response = client.post("/ingest")

    assert response.status_code == 200
    assert response.json()["chunk_count"] == 2


def test_ask_endpoint(client: TestClient) -> None:
    response = client.post(
        "/ask",
        json={"question": "How is the API served?", "top_k": 3},
    )

    assert response.status_code == 200
    payload = response.json()
    assert "FastAPI" in payload["answer"]
    assert payload["sources"][0]["filename"] == "api.md"
