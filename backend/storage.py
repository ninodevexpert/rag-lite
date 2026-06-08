import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings

from backend.config import CHROMA_DIR, SQLITE_PATH, STORAGE_DIR, UPLOADS_DIR
from backend.models import DocumentOut, SummaryOut
from backend.services.chunking import TextChunk


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


class AppStorage:
    def __init__(self) -> None:
        STORAGE_DIR.mkdir(exist_ok=True)
        UPLOADS_DIR.mkdir(exist_ok=True)
        CHROMA_DIR.mkdir(exist_ok=True)
        self.db_path = SQLITE_PATH
        self.chroma = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(
                anonymized_telemetry=False,
                chroma_product_telemetry_impl="backend.chroma_telemetry.NoopTelemetry",
                chroma_telemetry_impl="backend.chroma_telemetry.NoopTelemetry",
            ),
        )
        self.collection: Collection = self.chroma.get_or_create_collection("rag_chunks")
        self.init_db()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def init_db(self) -> None:
        with self.connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    pages INTEGER NOT NULL DEFAULT 0,
                    chunks INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    sources_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id)
                )
                """
            )

    def create_document(self, *, document_id: str, filename: str, stored_path: Path, size_bytes: int) -> DocumentOut:
        timestamp = now_iso()
        with self.connect() as db:
            db.execute(
                """
                INSERT INTO documents (id, filename, stored_path, size_bytes, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (document_id, filename, str(stored_path), size_bytes, "processing", timestamp, timestamp),
            )
        return self.get_document(document_id)

    def update_document(
        self,
        document_id: str,
        *,
        status: str,
        pages: int | None = None,
        chunks: int | None = None,
        error: str | None = None,
    ) -> None:
        current = self.get_document_row(document_id)
        with self.connect() as db:
            db.execute(
                """
                UPDATE documents
                SET status = ?, pages = ?, chunks = ?, error = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    current["pages"] if pages is None else pages,
                    current["chunks"] if chunks is None else chunks,
                    error,
                    now_iso(),
                    document_id,
                ),
            )

    def list_documents(self) -> list[DocumentOut]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [self.row_to_document(row) for row in rows]

    def get_document(self, document_id: str) -> DocumentOut:
        return self.row_to_document(self.get_document_row(document_id))

    def get_document_row(self, document_id: str) -> sqlite3.Row:
        with self.connect() as db:
            row = db.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if row is None:
            raise KeyError(document_id)
        return row

    def add_chunks(self, document_id: str, filename: str, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        ids = [f"{document_id}:{chunk.chunk_index}" for chunk in chunks]
        metadatas = [
            {
                "document_id": document_id,
                "filename": filename,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]
        self.collection.upsert(
            ids=ids,
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query_chunks(
        self,
        *,
        embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[dict]:
        where = None
        if document_ids:
            where = {"document_id": document_ids[0]} if len(document_ids) == 1 else {"document_id": {"$in": document_ids}}

        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            {"text": text, "metadata": metadata, "distance": distance}
            for text, metadata, distance in zip(documents, metadatas, distances, strict=False)
        ]

    def get_document_chunks(self, document_id: str) -> list[dict]:
        row = self.get_document_row(document_id)
        total_chunks = int(row["chunks"])
        if total_chunks == 0:
            return []

        ids = [f"{document_id}:{index}" for index in range(total_chunks)]
        result = self.collection.get(ids=ids, include=["documents", "metadatas"])
        items = [
            {"text": text, "metadata": metadata}
            for text, metadata in zip(result.get("documents", []), result.get("metadatas", []), strict=False)
        ]
        return sorted(items, key=lambda item: int(item["metadata"]["chunk_index"]))

    def create_summary(self, *, document_id: str, content: str, sources_count: int) -> SummaryOut:
        timestamp = now_iso()
        word_count = len(content.split())
        with self.connect() as db:
            cursor = db.execute(
                """
                INSERT INTO summaries (document_id, content, word_count, sources_count, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (document_id, content, word_count, sources_count, timestamp),
            )
            summary_id = cursor.lastrowid
        return self.get_summary(int(summary_id))

    def get_summary(self, summary_id: int) -> SummaryOut:
        with self.connect() as db:
            row = db.execute(
                """
                SELECT summaries.*, documents.filename
                FROM summaries
                JOIN documents ON summaries.document_id = documents.id
                WHERE summaries.id = ?
                """,
                (summary_id,),
            ).fetchone()
        if row is None:
            raise KeyError(summary_id)
        return self.row_to_summary(row)

    def list_summaries(self) -> list[SummaryOut]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT summaries.*, documents.filename
                FROM summaries
                JOIN documents ON summaries.document_id = documents.id
                ORDER BY summaries.created_at DESC
                """
            ).fetchall()
        return [self.row_to_summary(row) for row in rows]

    @staticmethod
    def row_to_document(row: sqlite3.Row) -> DocumentOut:
        return DocumentOut(
            id=row["id"],
            filename=row["filename"],
            size_bytes=row["size_bytes"],
            pages=row["pages"],
            chunks=row["chunks"],
            status=row["status"],
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def row_to_summary(row: sqlite3.Row) -> SummaryOut:
        return SummaryOut(
            id=row["id"],
            document_id=row["document_id"],
            filename=row["filename"],
            content=row["content"],
            word_count=row["word_count"],
            sources_count=row["sources_count"],
            created_at=row["created_at"],
        )
