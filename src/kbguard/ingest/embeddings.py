import dataclasses
from collections.abc import Callable
from typing import Any

from kbguard.config import EmbeddingsConfig
from kbguard.models import Chunk


class EmbeddingError(Exception):
    """Raised when the configured embedding provider's library isn't
    installed — names the exact extra to install."""


class Embedder:
    """A text -> vector function that can also embed many texts in one go,
    which is far faster than one call per chunk, locally or over an API."""

    def __init__(
        self,
        one: Callable[[str], list[float]],
        many: Callable[[list[str]], list[list[float]]],
    ) -> None:
        self._one = one
        self.many = many

    def __call__(self, text: str) -> list[float]:
        return self._one(text)


def get_embedder(config: EmbeddingsConfig) -> Embedder:
    """Returns an embedder for the configured provider/model.

    The model loads lazily on first real use. If every chunk already has a
    stored embedding, the embedder is never called, so nothing is loaded.
    """
    if config.provider == "sentence-transformers":
        return _sentence_transformers_embedder(config.model)
    return _litellm_embedder(config.model)


def _sentence_transformers_embedder(model_name: str) -> Embedder:
    model: Any = None

    def load() -> Any:
        nonlocal model
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "embeddings.provider=sentence-transformers needs the 'sentence-transformers' "
                    'extra: pip install "kbguard[sentence-transformers]"'
                ) from exc
            model = SentenceTransformer(model_name)
        return model

    def one(text: str) -> list[float]:
        return [float(x) for x in load().encode(text)]

    def many(texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vector] for vector in load().encode(texts)]

    return Embedder(one, many)


def _litellm_embedder(model_name: str) -> Embedder:
    def many(texts: list[str]) -> list[list[float]]:
        try:
            import litellm
        except ImportError as exc:
            raise EmbeddingError(
                'embeddings.provider=litellm needs the \'litellm\' extra: pip install "kbguard[litellm]"'
            ) from exc

        response = litellm.embedding(model=model_name, input=texts)
        return [[float(x) for x in item["embedding"]] for item in response["data"]]

    return Embedder(lambda text: many([text])[0], many)


def embed_chunk(chunk: Chunk, embedder: Callable[[str], list[float]], reuse_stored: bool) -> Chunk:
    """Applies the reuse-or-recompute policy, separate from get_embedder,
    which only knows how to compute a vector, not when to bother. Returns
    the same Chunk instance when reusing (immutable-pipeline convention).
    """
    if reuse_stored and chunk.embedding is not None:
        return chunk
    return dataclasses.replace(chunk, embedding=embedder(chunk.text))


def embed_chunks(
    chunks: list[Chunk], embedder: Callable[[str], list[float]], reuse_stored: bool
) -> list[Chunk]:
    """embed_chunk for a whole batch, in one embedder call where the
    embedder supports it. Order is preserved."""
    missing = [i for i, c in enumerate(chunks) if not (reuse_stored and c.embedding is not None)]
    if not missing:
        return chunks

    texts = [chunks[i].text for i in missing]
    many = getattr(embedder, "many", None)
    vectors = many(texts) if many is not None else [embedder(text) for text in texts]

    result = list(chunks)
    for i, vector in zip(missing, vectors, strict=True):
        result[i] = dataclasses.replace(chunks[i], embedding=vector)
    return result
