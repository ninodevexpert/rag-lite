# Prompt inicial para implementar RAG Lite

Actúa como un senior software engineer full-stack. Implementa desde cero un MVP local llamado **RAG Lite**: una aplicación web para subir PDFs, indexarlos con embeddings, chatear contra el contenido de esos documentos y generar resúmenes.

## Objetivo

Construye una aplicación local con:

- Frontend web sencillo para subir PDFs, ver estado de procesado, seleccionar contexto, chatear y generar resúmenes.
- Backend Python con FastAPI.
- Extracción de texto desde PDF.
- Chunking con solape.
- Embeddings usando un servicio OpenAI-compatible.
- Vector database local persistente.
- Respuestas de chat con recuperación semántica y citas de fuentes.
- Resúmenes por documento.

La app debe estar optimizada para prototipo educativo/local, no para producción multiusuario.

## Stack obligatorio

Usa estas tecnologías:

- Backend: `Python`, `FastAPI`, `uvicorn`
- Frontend: HTML/CSS/JavaScript vanilla, servido desde FastAPI
- PDF parsing: `pypdf`
- Cliente OpenAI-compatible: `openai`
- Vector DB: `ChromaDB` persistente local
- Metadata DB: `SQLite`
- Configuración: `.env` con `python-dotenv`
- Tests: `pytest`

## Servicio de inferencia

El backend debe usar un proveedor OpenAI-compatible llamado DevExpert Inference:

- Base URL: `https://inference.devexpert.io/v1`
- API key: leer exclusivamente desde `.env`
- Variable esperada: `DEVEXPERT_API_KEY`
- Modelo de chat por defecto: `mimo-v2.5`
- Modelo de chat pro opcional: `mimo-v2.5-pro`
- Modelo de embeddings: `text-embedding-3-small`

No expongas nunca la API key en el frontend.

Ejemplo de inicialización:

```python
from openai import OpenAI

client = OpenAI(
    api_key=DEVEXPERT_API_KEY,
    base_url="https://inference.devexpert.io/v1",
)
```

## Arquitectura esperada

Propón y crea una estructura similar a esta:

```text
.
├── index.html
├── requirements.txt
├── README.md
├── .env
├── .gitignore
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── models.py
│   ├── storage.py
│   └── services/
│       ├── __init__.py
│       ├── pdf.py
│       ├── chunking.py
│       ├── llm.py
│       └── rag.py
└── tests/
    ├── test_chunking.py
    ├── test_pdf.py
    ├── test_rag.py
    ├── test_api.py
    └── test_devexpert_embeddings_integration.py
```

## Persistencia local

Usa esta estructura de datos local:

```text
storage/
├── uploads/              # PDFs subidos
├── chroma/               # índice ChromaDB
└── rag_lite.sqlite3      # documentos, estados y resúmenes
```

La carpeta `storage/` debe estar ignorada por git.

SQLite debe guardar al menos:

- `documents`
  - `id`
  - `filename`
  - `stored_path`
  - `size_bytes`
  - `pages`
  - `chunks`
  - `status`: `processing`, `processed`, `error`
  - `error`
  - `created_at`
  - `updated_at`
- `summaries`
  - `id`
  - `document_id`
  - `content`
  - `word_count`
  - `sources_count`
  - `created_at`

ChromaDB debe guardar cada chunk con metadata:

- `document_id`
- `filename`
- `page`
- `chunk_index`

## Flujo de ingesta

Implementa `POST /api/documents`:

1. Validar que el fichero es PDF.
2. Rechazar ficheros mayores de 10MB.
3. Guardar el PDF en `storage/uploads`.
4. Crear registro SQLite con estado `processing`.
5. Procesar en background:
   - Extraer texto con `pypdf`, página a página.
   - Normalizar espacios.
   - Crear chunks.
   - Generar embeddings con `text-embedding-3-small`.
   - Guardar chunks + embeddings + metadata en ChromaDB.
   - Actualizar documento a `processed`.
6. Si algo falla, actualizar estado a `error` y guardar el mensaje.

## Chunking

Implementa chunking propio por palabras:

- Tamaño por defecto: 900 palabras.
- Solape por defecto: 150 palabras.
- Cada chunk debe conservar:
  - texto
  - página
  - índice global del chunk

Valida que:

- `chunk_words > 0`
- `overlap_words >= 0`
- `overlap_words < chunk_words`

## Flujo de chat RAG

Implementa `POST /api/chat` con body:

```json
{
  "question": "pregunta del usuario",
  "document_ids": ["opcional"],
  "history": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ],
  "top_k": 5
}
```

Comportamiento:

1. Generar embedding de la pregunta con DevExpert.
2. Buscar en ChromaDB los `top_k` chunks más relevantes.
3. Si `document_ids` está definido, filtrar por esos documentos.
4. Construir prompt con:
   - instrucciones de RAG
   - contexto recuperado
   - pregunta del usuario
   - historial corto, máximo 6 mensajes
5. Llamar a `mimo-v2.5`.
6. Devolver respuesta y fuentes.

Prompt de sistema recomendado:

```text
Eres un asistente RAG sobre documentos PDF subidos por el usuario.
Responde solo con información respaldada por el contexto.
Si el contexto no contiene la respuesta, dilo claramente.
Cita fuentes en formato [archivo, p. X] cuando uses información concreta.
Sé concreto y práctico.
```

Respuesta esperada:

```json
{
  "answer": "respuesta del asistente",
  "sources": [
    {
      "document_id": "...",
      "filename": "documento.pdf",
      "page": 3,
      "chunk_index": 7,
      "text": "fragmento recuperado"
    }
  ]
}
```

## Flujo de resúmenes

Implementa:

- `POST /api/summaries`
- `GET /api/summaries`

`POST /api/summaries` debe recibir:

```json
{
  "document_id": "...",
  "use_pro_model": false
}
```

Comportamiento:

1. Validar que el documento existe y está `processed`.
2. Recuperar todos sus chunks desde ChromaDB.
3. Si el documento es pequeño, generar resumen directo.
4. Si es largo, aplicar estrategia map-reduce:
   - resumir grupos de chunks
   - sintetizar los resúmenes parciales
5. Usar `mimo-v2.5` por defecto.
6. Usar `mimo-v2.5-pro` si `use_pro_model=true`.
7. Guardar el resumen en SQLite.

El resumen debe estar en español y estructurado con:

- visión general
- puntos clave
- datos importantes
- acciones, riesgos o decisiones si aparecen

## Endpoints obligatorios

Implementa estos endpoints:

```text
GET  /
GET  /api/health
POST /api/documents
GET  /api/documents
POST /api/chat
POST /api/summaries
GET  /api/summaries
```

`GET /` debe servir `index.html`.

`GET /api/health` debe devolver:

```json
{ "status": "ok" }
```

## UI

Implementa una UI funcional, no solo mock:

- Área drag & drop para subir PDFs.
- Listado de documentos con:
  - nombre
  - tamaño
  - páginas
  - chunks
  - estado
  - error si existe
- Selector de contexto:
  - todos los documentos procesados
  - un documento concreto
- Chat:
  - input de pregunta
  - mensajes usuario/asistente
  - fuentes debajo de la respuesta
- Resúmenes:
  - botón para generar resumen del documento seleccionado
  - lista de resúmenes persistidos

La UI debe llamar al backend con `fetch`.

No pongas la API key en JavaScript.

## Tests obligatorios

Añade tests con `pytest`:

1. Chunking:
   - conserva orden
   - respeta solape
   - conserva metadata de página
2. PDF:
   - extrae texto desde un PDF generado en test
3. RAG:
   - con LLM y storage mockeados
   - verifica que se construye contexto y fuentes
4. API:
   - rechaza no-PDF
   - acepta PDF válido y crea documento
5. Integración DevExpert embeddings:
   - test saltado por defecto
   - solo se ejecuta si `RUN_DEVEXPERT_INTEGRATION=1`
   - confirma que `text-embedding-3-small` responde

Ejemplo:

```bash
python3 -m pytest -q
RUN_DEVEXPERT_INTEGRATION=1 python3 -m pytest tests/test_devexpert_embeddings_integration.py -q
```

## README

Incluye instrucciones claras:

```bash
python3 -m pip install -r requirements.txt
```

Crear `.env`:

```bash
DEVEXPERT_API_KEY=tu_api_key
```

Arrancar:

```bash
python3 -m uvicorn backend.main:app --reload
```

Abrir:

```text
http://127.0.0.1:8000
```

## Criterios de aceptación

La implementación está terminada cuando:

- La app arranca con `uvicorn`.
- `GET /api/health` responde OK.
- Se puede subir un PDF.
- El PDF pasa a estado `processed`.
- Se crean chunks y embeddings en ChromaDB.
- Se puede preguntar sobre el documento.
- La respuesta incluye fuentes.
- Se puede generar resumen.
- Los documentos y resúmenes persisten tras reiniciar.
- `python3 -m pytest -q` pasa.
- El test de integración confirma acceso a `text-embedding-3-small` cuando se ejecuta con `RUN_DEVEXPERT_INTEGRATION=1`.

## Restricciones importantes

- No uses frameworks frontend pesados salvo que sea imprescindible.
- No expongas secretos al navegador.
- No guardes la API key en código.
- No uses embeddings locales salvo que se pida explícitamente.
- No inventes respuestas sin contexto documental.
- Mantén el MVP simple, local y fácil de ejecutar.

