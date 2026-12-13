"""FastAPI entry point for the PDF manual agent."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, StringConstraints

from rag_agent.agent import DEFAULT_MODEL, Answer, ManualAgent
from rag_agent.index import (
    DEFAULT_INDEX,
    DEFAULT_MANUALS,
    MAX_UPLOAD_BYTES,
    ManualIndex,
)
from rag_agent.nvidia import NVIDIAServiceError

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
    app.state.agent = ManualAgent(index, model, top_k)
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
        "embedding_model": index.embedding_model,
        "top_k": request.app.state.top_k,
    }


@app.post("/ask", response_model=Answer)
def ask(request: Request, payload: Question) -> Answer:
    try:
        return request.app.state.agent.ask(payload.question)
    except NVIDIAServiceError as exc:
        raise HTTPException(503, str(exc)) from exc
    except GraphRecursionError as exc:
        raise HTTPException(502, "The agent reached its tool-call limit.") from exc


@app.post("/upload")
def upload(request: Request, file: UploadFile) -> dict:
    """Index a text-based PDF for future questions."""
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "Open the app directly before uploading a PDF.")
    try:
        pdf = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(pdf) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Choose a PDF smaller than 20 MiB.")
        chunks, already_indexed = request.app.state.index.upload_pdf(
            file.filename or "", pdf
        )
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except NVIDIAServiceError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        "filename": file.filename,
        "indexed_chunks": chunks,
        "already_indexed": already_indexed,
    }
