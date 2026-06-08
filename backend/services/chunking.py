from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int
    chunk_index: int


def chunk_pages(
    pages: list[tuple[int, str]],
    *,
    chunk_words: int = 900,
    overlap_words: int = 150,
) -> list[TextChunk]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be >= 0 and lower than chunk_words")

    chunks: list[TextChunk] = []
    for page_number, text in pages:
        words = text.split()
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            chunk_text = " ".join(words[start:end]).strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        page=page_number,
                        chunk_index=len(chunks),
                    )
                )
            if end == len(words):
                break
            start = end - overlap_words

    return chunks
