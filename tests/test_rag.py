from backend.models import ChatMessage
from backend.services.rag import RagService


class FakeStorage:
    def __init__(self) -> None:
        self.requested_top_k = None
        self.requested_document_ids = None

    def query_chunks(self, *, embedding, top_k, document_ids):
        self.requested_top_k = top_k
        self.requested_document_ids = document_ids
        return [
            {
                "text": "Revenue grew in EMEA.",
                "metadata": {
                    "document_id": "doc-1",
                    "filename": "report.pdf",
                    "page": 4,
                    "chunk_index": 2,
                },
                "distance": 0.1,
            }
        ]


class FakeLLM:
    def __init__(self) -> None:
        self.messages = None

    def embed(self, texts):
        assert texts == ["What grew?"]
        return [[0.1, 0.2, 0.3]]

    def chat(self, *, model, messages, temperature=0.2):
        self.messages = messages
        return "Revenue grew in EMEA [report.pdf, p. 4]."


def test_rag_builds_context_and_sources() -> None:
    storage = FakeStorage()
    llm = FakeLLM()
    service = RagService(storage, llm)

    answer, sources = service.answer(
        question="What grew?",
        document_ids=["doc-1"],
        history=[ChatMessage(role="user", content="Previous question")],
        top_k=5,
    )

    assert answer.startswith("Revenue grew")
    assert storage.requested_top_k == 5
    assert storage.requested_document_ids == ["doc-1"]
    assert "Revenue grew in EMEA." in llm.messages[-1]["content"]
    assert sources[0].filename == "report.pdf"
    assert sources[0].page == 4
