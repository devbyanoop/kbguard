from collections.abc import Iterator
from typing import Any

from kbguard.adapters.base import AdapterConnectionError
from kbguard.config import resolve_env
from kbguard.models import Chunk

# Pinecone's own list() page size cap — a larger batch_size is silently
# clamped, not an error.
_MAX_LIST_PAGE_SIZE = 100

# Index methods default to no timeout at all, which let a throttled/stalled
# connection hang indefinitely under real load instead of failing cleanly.
# Note: Pinecone.list_indexes() has no timeout param at all — a real gap
# in the client itself that this adapter can't work around.
_DEFAULT_TIMEOUT = 30.0


class PineconeAdapter:
    name = "pinecone"
    iteration_mode = "full"

    def __init__(self) -> None:
        self._client: Any = None
        self._namespace = ""
        self._text_field = "text"
        self._indexes: dict[str, Any] = {}  # index name -> opened Index object, cached

    def connect(self, **settings: Any) -> None:
        try:
            from pinecone import Pinecone, PineconeException
        except ImportError as exc:
            raise ImportError(
                'the pinecone adapter needs the \'pinecone\' extra: pip install "kbguard[pinecone]" '
                "-- note this installs the `pinecone` package, not the deprecated `pinecone-client` "
                "(the old package now raises ImportError on its own, telling you to switch)"
            ) from exc

        api_key_env = settings.get("api_key_env")
        api_key = resolve_env(api_key_env) if api_key_env else settings.get("api_key")
        # A Pinecone *index* is this adapter's "collection". A *namespace* is
        # a further subdivision within one index, with no equivalent in the
        # other stores, so it's an adapter-specific setting, not a Protocol one.
        self._namespace = settings.get("namespace", "")
        # Pinecone has no separate text storage — it lives in metadata
        # under whatever key the client used (same as Qdrant).
        self._text_field = settings.get("text_field", "text")
        self._timeout = settings.get("timeout", _DEFAULT_TIMEOUT)
        client = Pinecone(api_key=api_key)

        try:
            # Pinecone(api_key=...) stays lazy and never raises for a bad
            # key. list_indexes() is the cheapest real call that proves the
            # key works, so connect() fails clearly instead of every later
            # call site needing its own wrapping.
            client.list_indexes()
        except PineconeException as exc:
            raise AdapterConnectionError(f"could not connect to Pinecone: {exc}") from exc

        self._client = client

    def _require_client(self) -> Any:
        if self._client is None:
            raise RuntimeError("PineconeAdapter.connect() must be called before use")
        return self._client

    def _index_for(self, collection: str) -> Any:
        if collection not in self._indexes:
            self._indexes[collection] = self._require_client().Index(collection)
        return self._indexes[collection]

    def collections(self) -> list[str]:
        # .names() is a method on the real client, not a plain attribute.
        return self._require_client().list_indexes().names()  # type: ignore[no-any-return]

    def count(self, collection: str) -> int:
        stats = self._index_for(collection).describe_index_stats(timeout=self._timeout)
        if self._namespace:
            summary = stats.namespaces.get(self._namespace)
            return summary.vector_count if summary is not None else 0
        return stats.total_vector_count  # type: ignore[no-any-return]

    def iter_chunks(
        self,
        collection: str,
        batch_size: int = 500,
        with_embeddings: bool = True,
    ) -> Iterator[Chunk]:
        index = self._index_for(collection)
        page_size = min(batch_size, _MAX_LIST_PAGE_SIZE)
        # index.list() yields bare ids only (no values/metadata) — fetch()
        # is the separate call that returns the actual vectors.
        for page in index.list(limit=page_size, namespace=self._namespace, timeout=self._timeout):
            ids = [item.id for item in page.vectors]
            if not ids:
                continue
            fetched = index.fetch(ids=ids, namespace=self._namespace, timeout=self._timeout)
            for vector_id, vector in fetched.vectors.items():
                yield self._to_chunk(vector_id, vector.values, vector.metadata, with_embeddings)

    def search(
        self,
        collection: str,
        query_vector: list[float],
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        index = self._index_for(collection)
        response = index.query(
            vector=query_vector,
            top_k=k,
            namespace=self._namespace,
            filter=filters,
            include_values=True,
            include_metadata=True,
            timeout=self._timeout,
        )
        # query() already returns best-match-first — no re-sorting needed.
        return [
            (self._to_chunk(match.id, match.values, match.metadata, True), float(match.score))
            for match in response.matches
        ]

    def _to_chunk(
        self, vector_id: str, values: list[float] | None, metadata: dict[str, Any] | None, with_embeddings: bool
    ) -> Chunk:
        metadata = dict(metadata or {})
        text = metadata.get(self._text_field, "")
        embedding = list(values) if with_embeddings and values is not None else None
        return Chunk(id=str(vector_id), text=str(text), embedding=embedding, metadata=metadata)
