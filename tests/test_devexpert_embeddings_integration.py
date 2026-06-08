import os

import pytest
from openai import AuthenticationError
from openai import OpenAI

from backend.config import DEVEXPERT_API_KEY, DEVEXPERT_BASE_URL, EMBEDDING_MODEL


@pytest.mark.skipif(
    os.environ.get("RUN_DEVEXPERT_INTEGRATION") != "1",
    reason="Set RUN_DEVEXPERT_INTEGRATION=1 to call DevExpert Inference",
)
def test_devexpert_embedding_model_responds() -> None:
    assert DEVEXPERT_API_KEY, "DEVEXPERT_API_KEY must be set in .env"

    client = OpenAI(api_key=DEVEXPERT_API_KEY, base_url=DEVEXPERT_BASE_URL)
    try:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input="Prueba corta para confirmar que el modelo de embeddings responde.",
        )
    except AuthenticationError as exc:
        pytest.fail(f"DevExpert rejected access to {EMBEDDING_MODEL}: {exc.message}")

    vector = response.data[0].embedding
    assert isinstance(vector, list)
    assert len(vector) > 0
    assert all(isinstance(value, float) for value in vector[:10])
