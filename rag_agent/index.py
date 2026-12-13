"""Build and query a persistent, page-aware PDF index."""

import hashlib
import os
from io import BytesIO
from pathlib import Path
from threading import Lock

import chromadb
from chromadb.config import Settings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from rag_agent.nvidia import nvidia_request, require_api_key

DEFAULT_MANUALS = "output/pdf"
DEFAULT_INDEX = ".chroma"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_CHUNKS = 500
BATCH_SIZE = 16


class Passage(BaseModel):
    source: str
    page: int
    text: str
    distance: float
    reference: str = Field(exclude=True)

    @property
    def citation(self) -> str:
        return f"[{self.source} p.{self.page}]"


def extract_passages(
    pdf: Path | BytesIO, source: str, limit: int | None = None
) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    records = []
    reader = PdfReader(pdf)
    if reader.is_encrypted:
        raise ValueError("Upload an unencrypted PDF.")
    for page_number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        for number, chunk in enumerate(splitter.split_text(text), 1):
            metadata = {"source": source, "page": page_number}
            records.append((f"{source}:{page_number}:{number}", chunk, metadata))
            if limit is not None and len(records) > limit:
                raise ValueError(
                    "This PDF has too much text. Split it into smaller files."
                )
    if not records:
        raise ValueError(f"{source} has no extractable text. OCR it before indexing.")
    return records


class ManualIndex:
    def __init__(self, pdf_dir: Path, index_dir: Path):
        require_api_key()
        self.embedding_model = os.getenv("RAG_EMBED_MODEL", DEFAULT_EMBEDDING_MODEL)
        paths = sorted(
            path
            for path in pdf_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        self.source_numbers = {
            path.relative_to(pdf_dir).as_posix(): number
            for number, path in enumerate(paths, 1)
        }

        digest = hashlib.sha256(
            f"manual-rag/nvidia/{self.embedding_model}/900/120/v1".encode()
        )
        for path in paths:
            digest.update(path.relative_to(pdf_dir).as_posix().encode() + b"\0")
            with path.open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())

        self.revision = digest.hexdigest()[:24]
        client = chromadb.PersistentClient(
            path=str(index_dir), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = client.get_or_create_collection(
            name=f"manuals-{self.revision}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        upload_revision = hashlib.sha256(
            f"manual-rag/nvidia/{self.embedding_model}/900/120/v1/uploads".encode()
        ).hexdigest()[:24]
        self.uploads = client.get_or_create_collection(
            name=f"uploads-{upload_revision}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        self.upload_lock = Lock()
        self.embedder = NVIDIAEmbeddings(
            model=self.embedding_model,
            truncate="END",
            timeout=30,
            max_batch_size=BATCH_SIZE,
        )
        expected = (self.collection.metadata or {}).get("indexed_chunks")
        if expected is None or self.collection.count() != expected:
            self._index(paths, pdf_dir)
        self.base_size = self.collection.count()

    @property
    def size(self) -> int:
        return self.base_size + self.uploads.count()

    def _index(self, paths: list[Path], pdf_dir: Path) -> None:
        records = []
        for path in paths:
            source = path.relative_to(pdf_dir).as_posix()
            records.extend(extract_passages(path, source))

        for start in range(0, len(records), BATCH_SIZE):
            ids, documents, metadatas = zip(
                *records[start : start + BATCH_SIZE], strict=True
            )
            with nvidia_request("document embedding"):
                vectors = self.embedder.embed_documents(list(documents))
            self.collection.upsert(
                ids=list(ids),
                documents=list(documents),
                metadatas=list(metadatas),
                embeddings=vectors,
            )
        self.collection.modify(metadata={"indexed_chunks": len(records)})

    def upload_pdf(self, filename: str, pdf: bytes) -> tuple[int, bool]:
        if not filename.lower().endswith(".pdf") or any(
            char in "/\\" or not char.isprintable() for char in filename
        ):
            raise ValueError("Choose a PDF with a valid filename.")
        if b"%PDF-" not in pdf[:1024]:
            raise ValueError("The file is not a valid PDF.")

        source = f"uploads/{filename}"
        checksum = hashlib.sha256(pdf).hexdigest()
        with self.upload_lock:
            existing = self.uploads.get(where={"source": source}, include=["metadatas"])
            if existing["metadatas"]:
                if existing["metadatas"][0]["checksum"] == checksum:
                    return len(existing["ids"]), True
                raise FileExistsError(
                    "That filename is already indexed. Rename the new file and try again."
                )

            try:
                records = extract_passages(
                    BytesIO(pdf), source, limit=MAX_UPLOAD_CHUNKS
                )
            except PyPdfError:
                raise ValueError(
                    "The PDF could not be read. Check that it opens correctly."
                ) from None
            ids, documents, metadata = zip(*records, strict=True)
            with nvidia_request("document embedding"):
                vectors = self.embedder.embed_documents(list(documents))
            # Publish all passages together, after every embedding has succeeded.
            ordinal = self.uploads.count() + 1
            self.uploads.add(
                ids=list(ids),
                documents=list(documents),
                embeddings=vectors,
                metadatas=[
                    {**record, "upload_ordinal": ordinal, "checksum": checksum}
                    for record in metadata
                ],
            )
            return len(ids), False

    def search(self, query: str, top_k: int) -> list[Passage]:
        upload_size = self.uploads.count()
        if not self.base_size and not upload_size:
            return []
        with nvidia_request("query embedding"):
            vector = self.embedder.embed_query(query)
        passages = []
        for collection, size in (
            (self.collection, self.base_size),
            (self.uploads, upload_size),
        ):
            if not size:
                continue
            hits = collection.query(
                query_embeddings=[vector],
                n_results=min(size, top_k),
                include=["documents", "metadatas", "distances"],
            )
            for text, metadata, distance in zip(
                hits["documents"][0],
                hits["metadatas"][0],
                hits["distances"][0],
                strict=True,
            ):
                source, page = metadata["source"], metadata["page"]
                ordinal = metadata.get("upload_ordinal")
                number = (
                    self.source_numbers[source]
                    if ordinal is None
                    else len(self.source_numbers) + ordinal
                )
                passages.append(
                    Passage(
                        source=source,
                        page=page,
                        text=text,
                        distance=distance,
                        reference=f"D{number}P{page}",
                    )
                )
        return sorted(passages, key=lambda passage: passage.distance)[:top_k]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf-dir", type=Path, default=os.getenv("RAG_PDF_DIR", DEFAULT_MANUALS)
    )
    parser.add_argument(
        "--index-dir", type=Path, default=os.getenv("RAG_INDEX_DIR", DEFAULT_INDEX)
    )
    args = parser.parse_args()
    index = ManualIndex(args.pdf_dir, args.index_dir)
    print(f"Indexed {index.size} chunks in collection {index.revision}")
