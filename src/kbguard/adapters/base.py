from collections.abc import Iterator
from typing import Any, Literal, Protocol

from kbguard.models import Chunk


class AdapterConnectionError(Exception):
    """Can't reach or authenticate to the store (bad host, down, bad creds).
    Not a config error (ValueError) or missing env var (ConfigError) —
    wraps the client library's own exception so cli.py can show one clean
    message instead of a raw traceback."""


class VectorStoreAdapter(Protocol):
    """The only contract kbguard knows about a vector store — downstream
    code works on `Chunk` records, never a store-specific client."""

    name: str

    # "full": iter_chunks() walks the whole collection. "sampled": the store
    # has no enumeration API, so it approximates via search (bridge_langchain.py).
    iteration_mode: Literal["full", "sampled"]

    def connect(self, **settings: Any) -> None: ...

    def collections(self) -> list[str]: ...

    def count(self, collection: str) -> int: ...

    def iter_chunks(
        self,
        collection: str,
        batch_size: int = 500,
        with_embeddings: bool = True,
    ) -> Iterator[Chunk]:
        """Pages through the whole collection, yielding one Chunk at a time —
        never holds the full set in memory."""
        ...

    def search(
        self,
        collection: str,
        query_vector: list[float],
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Best-match-first. Scores are only comparable within one call —
        not across adapters/collections, and not on an assumed scale."""
        ...
