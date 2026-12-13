"""Build and query a persistent, page-aware PDF index."""

import hashlib
import os
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from pypdf import PdfReader

from rag_agent.nvidia import nvidia_request, require_api_key

DEFAULT_MANUALS = "output/pdf"
DEFAULT_INDEX = ".chroma"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"


class Passage(BaseModel):
    source: str
    page: int
    text: str
    distance: float

    @property
    def citation(self) -> str:
        return f"[{self.source} p.{self.page}]"


class ManualIndex:
    def __init__(self, pdf_dir: Path, index_dir: Path):
        require_api_key()
        self.embedding_model = os.getenv("RAG_EMBED_MODEL", DEFAULT_EMBEDDING_MODEL)
        paths = sorted(
            path
            for path in pdf_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        if not paths:
            raise ValueError(f"No PDFs found in {pdf_dir}")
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
        self.embedder = NVIDIAEmbeddings(
            model=self.embedding_model, truncate="END", timeout=30, max_batch_size=16
        )
        expected = (self.collection.metadata or {}).get("indexed_chunks")
        if expected is None or self.collection.count() != expected:
            self._index(paths, pdf_dir)
        self.size = self.collection.count()

    def reference_id(self, passage: Passage) -> str:
        return f"D{self.source_numbers[passage.source]}P{passage.page}"

    def _index(self, paths: list[Path], pdf_dir: Path) -> None:
        splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
        records = []
        for path in paths:
            source = path.relative_to(pdf_dir).as_posix()
            file_count = 0
            for page_number, page in enumerate(PdfReader(path).pages, 1):
                text = (page.extract_text() or "").strip()
                for number, chunk in enumerate(splitter.split_text(text), 1):
                    metadata = {"source": source, "page": page_number}
                    records.append(
                        (f"{source}:{page_number}:{number}", chunk, metadata)
                    )
                    file_count += 1
            if file_count == 0:
                raise ValueError(
                    f"{source} has no extractable text. OCR it before indexing."
                )

        for start in range(0, len(records), 16):
            ids, documents, metadatas = zip(*records[start : start + 16], strict=True)
            with nvidia_request("document embedding"):
                vectors = self.embedder.embed_documents(list(documents))
            self.collection.upsert(
                ids=list(ids),
                documents=list(documents),
                metadatas=list(metadatas),
                embeddings=vectors,
            )
        self.collection.modify(metadata={"indexed_chunks": len(records)})

    def search(self, query: str, top_k: int) -> list[Passage]:
        with nvidia_request("query embedding"):
            vector = self.embedder.embed_query(query)
        hits = self.collection.query(
            query_embeddings=[vector],
            n_results=min(self.size, top_k),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Passage(
                source=metadata["source"],
                page=metadata["page"],
                text=text,
                distance=distance,
            )
            for text, metadata, distance in zip(
                hits["documents"][0],
                hits["metadatas"][0],
                hits["distances"][0],
                strict=True,
            )
        ]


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
