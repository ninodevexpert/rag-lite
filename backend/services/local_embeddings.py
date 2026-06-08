import hashlib
import math
import re
from collections.abc import Sequence


TOKEN_RE = re.compile(r"[\wáéíóúüñÁÉÍÓÚÜÑ]+", re.UNICODE)


def embed_texts(texts: Sequence[str], *, dimensions: int = 384) -> list[list[float]]:
    return [embed_text(text, dimensions=dimensions) for text in texts]


def embed_text(text: str, *, dimensions: int = 384) -> list[float]:
    vector = [0.0] * dimensions
    tokens = TOKEN_RE.findall(text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
