# RAG Lite

MVP local para subir PDFs, indexarlos con embeddings de DevExpert Inference y chatear/resumir usando un backend FastAPI.

## Setup

```bash
python3 -m pip install -r requirements.txt
export DEVEXPERT_API_KEY="tu_api_key"
python3 -m uvicorn backend.main:app --reload
```

También puedes crear un `.env` en la raíz:

```bash
DEVEXPERT_API_KEY=tu_api_key
```

Abre `http://127.0.0.1:8000`.

## Modelos

- Base URL: `https://inference.devexpert.io/v1`
- Chat: `mimo-v2.5`
- Chat pro opcional: `mimo-v2.5-pro`
- Embeddings: `text-embedding-3-small`.

Para comprobar acceso real al modelo de embeddings:

```bash
RUN_DEVEXPERT_INTEGRATION=1 python3 -m pytest tests/test_devexpert_embeddings_integration.py -q
```

Si tu API key todavía no tiene acceso a `text-embedding-3-small`, DevExpert devolverá `key_model_access_denied`. Existe un fallback local opcional para demos (`ALLOW_LOCAL_EMBEDDINGS_FALLBACK=1` en `.env`), pero por defecto está desactivado para asegurar que se use DevExpert.

## Endpoints

- `POST /api/documents`: sube e indexa un PDF.
- `GET /api/documents`: lista documentos.
- `POST /api/chat`: pregunta sobre los documentos procesados.
- `POST /api/summaries`: genera un resumen del documento seleccionado.
- `GET /api/summaries`: lista resúmenes.
