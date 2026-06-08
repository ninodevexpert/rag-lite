from backend.services.local_embeddings import embed_texts


def test_local_embeddings_are_deterministic_and_normalized() -> None:
    first = embed_texts(["hola mundo"])[0]
    second = embed_texts(["hola mundo"])[0]

    assert first == second
    assert len(first) == 384
    assert abs(sum(value * value for value in first) - 1.0) < 0.000001
