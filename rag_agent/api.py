"""FastAPI entry point for the PDF manual agent."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.errors import GraphRecursionError
from ollama import ResponseError
from pydantic import BaseModel, StringConstraints

from rag_agent.agent import DEFAULT_MODEL, Answer, ManualAgent
from rag_agent.index import DEFAULT_INDEX, DEFAULT_MANUALS, ManualIndex

logger = logging.getLogger(__name__)
UI_DIR = Path(__file__).resolve().parent / "ui"


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    top_k = int(os.getenv("RAG_TOP_K", "3"))
    if not 1 <= top_k <= 10:
        raise ValueError("RAG_TOP_K must be between 1 and 10")
    index = ManualIndex(
        Path(os.getenv("RAG_PDF_DIR", DEFAULT_MANUALS)),
        Path(os.getenv("RAG_INDEX_DIR", DEFAULT_INDEX)),
    )
    model = os.getenv("RAG_MODEL", DEFAULT_MODEL)
    app.state.agent = ManualAgent(
        index, model, os.getenv("RAG_OLLAMA_URL", "http://127.0.0.1:11434"), top_k
    )
    app.state.index = index
    app.state.model = model
    app.state.top_k = top_k
    yield


app = FastAPI(title="Manual RAG Agent", version="0.1.0", lifespan=lifespan)
app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


@app.get("/health")
def health(request: Request) -> dict:
    """Report index readiness and agent configuration."""
    index = request.app.state.index
    return {
        "status": "ok",
        "indexed_chunks": index.size,
        "index_revision": index.revision,
        "model": request.app.state.model,
        "top_k": request.app.state.top_k,
    }


@app.post("/ask", response_model=Answer)
def ask(request: Request, payload: Question) -> Answer:
    try:
        return request.app.state.agent.ask(payload.question)
    except (ConnectionError, httpx.RequestError, ResponseError) as exc:
        logger.warning("Inference unavailable: %s", exc)
        raise HTTPException(
            503, "Ollama is unavailable. Check the configured server and model."
        ) from exc
    except GraphRecursionError as exc:
        raise HTTPException(502, "The agent reached its tool-call limit.") from exc
