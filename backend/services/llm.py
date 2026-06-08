from collections.abc import Sequence

from openai import APIStatusError
from openai import OpenAI

from backend.config import ALLOW_LOCAL_EMBEDDINGS_FALLBACK, DEVEXPERT_API_KEY, DEVEXPERT_BASE_URL, EMBEDDING_MODEL
from backend.services.local_embeddings import embed_texts


_USE_LOCAL_EMBEDDINGS = False


class DevExpertClient:
    def __init__(self) -> None:
        if not DEVEXPERT_API_KEY:
            raise RuntimeError("DEVEXPERT_API_KEY is not configured in .env")
        self.client = OpenAI(api_key=DEVEXPERT_API_KEY, base_url=DEVEXPERT_BASE_URL)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        global _USE_LOCAL_EMBEDDINGS
        if _USE_LOCAL_EMBEDDINGS:
            return embed_texts(texts)

        try:
            response = self.client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=list(texts),
            )
            return [item.embedding for item in response.data]
        except APIStatusError as exc:
            if exc.status_code == 401 and ALLOW_LOCAL_EMBEDDINGS_FALLBACK:
                _USE_LOCAL_EMBEDDINGS = True
                return embed_texts(texts)
            raise

    def chat(self, *, model: str, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
