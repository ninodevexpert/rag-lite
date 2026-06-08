from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    size_bytes: int
    pages: int = 0
    chunks: int = 0
    status: str
    error: str | None = None
    created_at: str
    updated_at: str


class SummaryOut(BaseModel):
    id: int
    document_id: str
    filename: str
    content: str
    word_count: int
    sources_count: int
    created_at: str


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    document_ids: list[str] | None = None
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=12)


class SourceOut(BaseModel):
    document_id: str
    filename: str
    page: int
    chunk_index: int
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceOut]


class SummaryRequest(BaseModel):
    document_id: str
    use_pro_model: bool = False
