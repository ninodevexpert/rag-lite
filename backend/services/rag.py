from backend.config import DEFAULT_CHAT_MODEL, PRO_CHAT_MODEL
from backend.models import ChatMessage, SourceOut
from backend.services.llm import DevExpertClient
from backend.storage import AppStorage


SYSTEM_PROMPT = """Eres un asistente RAG sobre documentos PDF subidos por el usuario.
Responde solo con información respaldada por el contexto.
Si el contexto no contiene la respuesta, dilo claramente.
Cita fuentes en formato [archivo, p. X] cuando uses información concreta.
Sé concreto y práctico."""


class RagService:
    def __init__(self, storage: AppStorage, llm: DevExpertClient | None = None) -> None:
        self.storage = storage
        self.llm = llm or DevExpertClient()

    def answer(
        self,
        *,
        question: str,
        document_ids: list[str] | None,
        history: list[ChatMessage],
        top_k: int,
    ) -> tuple[str, list[SourceOut]]:
        query_embedding = self.llm.embed([question])[0]
        matches = self.storage.query_chunks(embedding=query_embedding, top_k=top_k, document_ids=document_ids)
        context = self._format_context(matches)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for item in history[-6:]:
            messages.append({"role": item.role, "content": item.content})

        messages.append(
            {
                "role": "user",
                "content": f"Contexto recuperado:\n{context}\n\nPregunta: {question}",
            }
        )
        answer = self.llm.chat(model=DEFAULT_CHAT_MODEL, messages=messages)
        return answer, self._sources_from_matches(matches)

    def summarize(self, *, document_id: str, use_pro_model: bool = False) -> str:
        chunks = self.storage.get_document_chunks(document_id)
        if not chunks:
            raise ValueError("Document has no indexed chunks")

        model = PRO_CHAT_MODEL if use_pro_model else DEFAULT_CHAT_MODEL
        groups = self._group_chunks(chunks, max_words=4500)
        partials = [self._summarize_group(group, model=model) for group in groups]
        if len(partials) == 1:
            return partials[0]

        messages = [
            {"role": "system", "content": "Sintetiza resúmenes parciales de un PDF en un resumen ejecutivo claro en español."},
            {
                "role": "user",
                "content": "Combina estos resúmenes parciales. Incluye ideas clave, decisiones, riesgos y acciones si existen:\n\n"
                + "\n\n---\n\n".join(partials),
            },
        ]
        return self.llm.chat(model=model, messages=messages, temperature=0.2)

    def _summarize_group(self, chunks: list[dict], *, model: str) -> str:
        context = self._format_context(chunks)
        messages = [
            {
                "role": "system",
                "content": "Resume el contenido de un PDF en español. Mantén fidelidad al documento y cita páginas relevantes.",
            },
            {
                "role": "user",
                "content": "Genera un resumen estructurado con: visión general, puntos clave, datos importantes y acciones/riesgos si aparecen.\n\n"
                + context,
            },
        ]
        return self.llm.chat(model=model, messages=messages, temperature=0.2)

    @staticmethod
    def _group_chunks(chunks: list[dict], *, max_words: int) -> list[list[dict]]:
        groups: list[list[dict]] = []
        current: list[dict] = []
        current_words = 0
        for chunk in chunks:
            words = len(chunk["text"].split())
            if current and current_words + words > max_words:
                groups.append(current)
                current = []
                current_words = 0
            current.append(chunk)
            current_words += words
        if current:
            groups.append(current)
        return groups

    @staticmethod
    def _format_context(matches: list[dict]) -> str:
        if not matches:
            return "No hay contexto recuperado."
        blocks = []
        for item in matches:
            metadata = item["metadata"]
            blocks.append(
                f"[{metadata['filename']}, p. {metadata['page']}, chunk {metadata['chunk_index']}]\n{item['text']}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _sources_from_matches(matches: list[dict]) -> list[SourceOut]:
        sources: list[SourceOut] = []
        seen: set[tuple[str, int, int]] = set()
        for item in matches:
            metadata = item["metadata"]
            key = (metadata["document_id"], int(metadata["page"]), int(metadata["chunk_index"]))
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                SourceOut(
                    document_id=metadata["document_id"],
                    filename=metadata["filename"],
                    page=int(metadata["page"]),
                    chunk_index=int(metadata["chunk_index"]),
                    text=item["text"],
                )
            )
        return sources
