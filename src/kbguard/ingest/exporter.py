from collections.abc import Callable, Iterator

from kbguard.adapters.base import VectorStoreAdapter
from kbguard.ingest.embeddings import embed_chunk
from kbguard.ingest.metadata import apply_metadata_map, validate_metadata_map
from kbguard.models import Chunk


def export_chunks(
    adapter: VectorStoreAdapter,
    collection: str,
    metadata_map: dict[str, str],
    embedder: Callable[[str], list[float]],
    reuse_stored: bool = True,
    batch_size: int = 500,
) -> Iterator[Chunk]:
    """Drives one full export: iter_chunks() -> metadata mapping ->
    embedding fill-in, yielding populated Chunks for the snapshot writer.

    This function isn't itself a generator (no `yield` in its body), so
    validate_metadata_map() runs the moment it's called rather than being
    deferred until the returned iterator is first consumed.
    """
    validate_metadata_map(metadata_map)
    # with_embeddings tracks reuse_stored — no point fetching embeddings
    # that would just be discarded.
    chunks = adapter.iter_chunks(collection, batch_size=batch_size, with_embeddings=reuse_stored)
    return _export_chunks(chunks, metadata_map, embedder, reuse_stored)


def _export_chunks(
    chunks: Iterator[Chunk],
    metadata_map: dict[str, str],
    embedder: Callable[[str], list[float]],
    reuse_stored: bool,
) -> Iterator[Chunk]:
    for chunk in chunks:
        chunk = apply_metadata_map(chunk, metadata_map)
        chunk = embed_chunk(chunk, embedder, reuse_stored)
        yield chunk
