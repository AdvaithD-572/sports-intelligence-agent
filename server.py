"""FastAPI server for the Sports Intelligence Agent frontend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sports_agent import SportsKnowledgeBase, run_agent

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"

app = FastAPI(title="Sports Intelligence Agent", version="1.0.0")
app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")


class QuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=6)


@lru_cache(maxsize=1)
def knowledge_base() -> SportsKnowledgeBase:
    return SportsKnowledgeBase()


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, object]:
    base = knowledge_base()
    return {"ready": True, "stats": {"source_cards": len(base.records), **base.counts}}


@app.post("/api/ask")
def ask(payload: QuestionRequest) -> dict[str, object]:
    try:
        return run_agent(knowledge_base(), payload.question.strip(), payload.top_k)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"The local agent could not complete this request: {error}") from error
