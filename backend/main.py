import shutil
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import BASE_DIR, MAX_UPLOAD_BYTES, UPLOADS_DIR
from backend.models import ChatRequest, ChatResponse, DocumentOut, SummaryOut, SummaryRequest
from backend.services.chunking import chunk_pages
from backend.services.llm import DevExpertClient
from backend.services.pdf import extract_pdf_pages
from backend.services.rag import RagService
from backend.storage import AppStorage

app = FastAPI(title="RAG Lite")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

storage = AppStorage()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/documents", response_model=DocumentOut)
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> DocumentOut:
    if file.content_type not in {"application/pdf", "application/octet-stream"} and not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    document_id = uuid.uuid4().hex
    safe_name = Path(file.filename).name
    stored_path = UPLOADS_DIR / f"{document_id}_{safe_name}"

    size = 0
    with stored_path.open("wb") as output:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                stored_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="PDF exceeds 10MB limit")
            output.write(chunk)

    document = storage.create_document(
        document_id=document_id,
        filename=safe_name,
        stored_path=stored_path,
        size_bytes=size,
    )
    background_tasks.add_task(process_document, document_id, stored_path, safe_name)
    return document


@app.get("/api/documents", response_model=list[DocumentOut])
def list_documents() -> list[DocumentOut]:
    return storage.list_documents()


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        rag = RagService(storage)
        answer, sources = rag.answer(
            question=request.question,
            document_ids=request.document_ids,
            history=request.history,
            top_k=request.top_k,
        )
        return ChatResponse(answer=answer, sources=sources)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/summaries", response_model=SummaryOut)
def create_summary(request: SummaryRequest) -> SummaryOut:
    try:
        document = storage.get_document(request.document_id)
        if document.status != "processed":
            raise HTTPException(status_code=409, detail="Document is not processed yet")
        rag = RagService(storage)
        content = rag.summarize(document_id=request.document_id, use_pro_model=request.use_pro_model)
        return storage.create_summary(
            document_id=request.document_id,
            content=content,
            sources_count=document.chunks,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/summaries", response_model=list[SummaryOut])
def list_summaries() -> list[SummaryOut]:
    return storage.list_summaries()


def process_document(document_id: str, stored_path: Path, filename: str) -> None:
    try:
        pages = extract_pdf_pages(stored_path)
        chunks = chunk_pages(pages)
        if not chunks:
            storage.update_document(document_id, status="error", pages=len(pages), chunks=0, error="No extractable text found")
            return

        llm = DevExpertClient()
        embeddings = llm.embed([chunk.text for chunk in chunks])
        storage.add_chunks(document_id, filename, chunks, embeddings)
        storage.update_document(document_id, status="processed", pages=len(pages), chunks=len(chunks), error=None)
    except Exception as exc:
        storage.update_document(document_id, status="error", error=str(exc))


app.mount("/storage", StaticFiles(directory=str(BASE_DIR / "storage")), name="storage")
