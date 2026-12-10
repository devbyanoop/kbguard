import hashlib
import random
from collections.abc import Iterator
from typing import Any

from kbguard.models import Chunk

# Deterministic so two scans of an unchanged collection sample the same way
# (a `diff` shouldn't see sampling noise). Not used for security.
_RANDOM_SEED = 0


def _require_setting(settings: dict[str, Any], key: str) -> Any:
    if key not in settings:
        raise ValueError(f"store.settings.{key} is required for the bridge_langchain adapter")
    return settings[key]


def _stable_id(page_content: str, metadata: dict[str, Any]) -> str:
    # Fallback when the wrapped store's Document.id is None. Content-based
    # so the same chunk gets the same id across scans; two distinct chunks
    # with identical text+metadata would collide (accepted gap).
    payload = page_content + repr(sorted(metadata.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class LangChainBridgeAdapter:
    """Wraps an existing LangChain VectorStore instead of connecting
    natively. VectorStore exposes no "iterate everything" or "count" API,
    only similarity search — so iter_chunks() approximates coverage via
    sampling (iteration_mode="sampled") and count() refuses to guess.

    Also: no search method returns embedding vectors, so every Chunk here
    has embedding=None regardless of with_embeddings — callers relying on
    `embeddings.reuse_stored` will recompute instead of reusing.
    """

    name = "bridge_langchain"
    iteration_mode = "sampled"

    def __init__(self) -> None:
        self._vectorstore: Any = None
        self._collection_name = "default"
        self._embedding_dim: int | None = None
        self._sample_queries: list[str] = []
        self._probe_count = 20

    def connect(self, **settings: Any) -> None:
        self._vectorstore = _require_setting(settings, "vectorstore")
        # No generic API to ask a VectorStore its embedding dimension, so
        # it's needed explicitly to generate random probe vectors.
        self._embedding_dim = _require_setting(settings, "embedding_dim")
        # Optional but recommended — real queries sample far better than
        # random probe vectors. See docs/guide/adapters/bridge-langchain.md.
        self._sample_queries = settings.get("sample_queries", [])
        self._probe_count = settings.get("probe_count", 20)
        self._collection_name = settings.get("collection", "default")

    def _require_vectorstore(self) -> Any:
        if self._vectorstore is None:
            raise RuntimeError("LangChainBridgeAdapter.connect() must be called before use")
        return self._vectorstore

    def collections(self) -> list[str]:
        # The VectorStore instance is already scoped to one collection/index.
        return [self._collection_name]

    def count(self, collection: str) -> int:
        raise NotImplementedError(
            "LangChainBridgeAdapter can't report an exact count -- the wrapped VectorStore has no "
            "universal count/enumerate method. iter_chunks() reports iteration_mode='sampled' instead "
            "of a count it has no way to verify; see docs/guide/adapters/bridge-langchain.md"
        )

    def iter_chunks(
        self,
        collection: str,
        batch_size: int = 500,
        with_embeddings: bool = True,
    ) -> Iterator[Chunk]:
        vectorstore = self._require_vectorstore()
        seen_ids: set[str] = set()

        for query in self._sample_queries:
            for doc, _score in vectorstore.similarity_search_with_score(query, k=batch_size):
                chunk = self._to_chunk(doc)
                if chunk.id in seen_ids:
                    continue
                seen_ids.add(chunk.id)
                yield chunk

        # Beyond sample_queries, probe with random vectors to broaden
        # coverage — still just a sample, not a guarantee.
        assert self._embedding_dim is not None  # guaranteed by connect()
        rng = random.Random(_RANDOM_SEED)
        for _ in range(self._probe_count):
            probe_vector = [rng.uniform(-1.0, 1.0) for _ in range(self._embedding_dim)]
            for doc in vectorstore.similarity_search_by_vector(probe_vector, k=batch_size):
                chunk = self._to_chunk(doc)
                if chunk.id in seen_ids:
                    continue
                seen_ids.add(chunk.id)
                yield chunk

    def search(
        self,
        collection: str,
        query_vector: list[float],
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if filters is not None:
            raise NotImplementedError("LangChainBridgeAdapter.search() doesn't support filters yet")

        vectorstore = self._require_vectorstore()
        # similarity_search_by_vector returns Documents best-match-first but
        # no real scores — this is a rank-based placeholder, not a real
        # similarity value; never compare it across adapters.
        docs = vectorstore.similarity_search_by_vector(query_vector, k=k)
        return [(self._to_chunk(doc), 1.0 - i * 0.001) for i, doc in enumerate(docs)]

    def _to_chunk(self, doc: Any) -> Chunk:
        metadata = dict(doc.metadata or {})
        chunk_id = doc.id if getattr(doc, "id", None) is not None else _stable_id(doc.page_content, metadata)
        return Chunk(id=chunk_id, text=doc.page_content, embedding=None, metadata=metadata)
