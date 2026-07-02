from fastapi import FastAPI

from app.api.routes import router


def create_app() -> FastAPI:
    app = FastAPI(
        title="llm-document-qa",
        description="Local-first RAG-style document Q&A with FastAPI.",
        version="0.1.0",
    )
    app.include_router(router)
    return app


app = create_app()
