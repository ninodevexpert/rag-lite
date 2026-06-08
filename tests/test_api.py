import importlib
import sys

from fastapi.testclient import TestClient


def load_app(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_LITE_STORAGE_DIR", str(tmp_path / "storage"))
    for name in list(sys.modules):
        if name == "backend.config" or name == "backend.main" or name == "backend.storage":
            sys.modules.pop(name)
    module = importlib.import_module("backend.main")
    return module


def test_upload_rejects_non_pdf(tmp_path, monkeypatch) -> None:
    module = load_app(tmp_path, monkeypatch)
    client = TestClient(module.app)

    response = client.post(
        "/api/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400


def test_upload_pdf_creates_document(tmp_path, monkeypatch) -> None:
    module = load_app(tmp_path, monkeypatch)

    def fake_process_document(document_id, stored_path, filename):
        module.storage.update_document(document_id, status="processed", pages=1, chunks=1)

    monkeypatch.setattr(module, "process_document", fake_process_document)
    client = TestClient(module.app)

    response = client.post(
        "/api/documents",
        files={"file": ("sample.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "sample.pdf"
    assert body["status"] == "processing"

    documents = client.get("/api/documents").json()
    assert documents[0]["status"] == "processed"
