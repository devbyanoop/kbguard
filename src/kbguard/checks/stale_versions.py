import re
from collections import defaultdict
from collections.abc import Iterator
from typing import Any, cast

from kbguard.checks.base import CheckContext
from kbguard.config import StaleVersionsCheckConfig
from kbguard.ingest.snapshot import SnapshotReader
from kbguard.models import Chunk, Finding, Severity, compute_fingerprint

# Nearest neighbors checked for the current version also appearing.
_SELF_RETRIEVAL_TOP_K = 5

# Strips one trailing version-ish marker so "refund-policy-2024" and
# "refund-policy-2025" group as the same document family. A heuristic,
# not a parser — expected to misfire on unusual naming.
_VERSION_MARKER_RE = re.compile(r"[-_]?(v\d+(\.\d+)*|final|draft|\d{4}(-\d{2}-\d{2})?)$", re.IGNORECASE)


class StaleVersionsCheck:
    name = "stale_versions"
    default_severity: Severity = "warn"

    def run(self, snapshot: SnapshotReader, ctx: CheckContext) -> Iterator[Finding]:
        config = cast(StaleVersionsCheckConfig, ctx.config)
        if not config.enabled:
            return

        chunks = {c.id: c for c in snapshot.chunks()}
        for family in _document_families(chunks):
            # Precomputed once so the None case can be filtered here, where
            # mypy can narrow it, rather than inside sorted()'s key lambda.
            sort_keys = {cid: key for cid in family if (key := _sort_key(chunks[cid])) is not None}
            if len(sort_keys) < 2:
                continue  # fewer than 2 orderable members -> nothing to flag

            ordered = sorted(sort_keys, key=sort_keys.__getitem__)
            newest_id = ordered[-1]
            # One document is usually many chunks, so every chunk of the
            # newest version is current, not just the one that sorted last.
            current_ids = {
                cid for cid in ordered if _is_same_version(chunks[cid], chunks[newest_id], sort_keys[cid], sort_keys[newest_id])
            }
            for older_id in ordered:
                if older_id not in current_ids:
                    yield _build_finding(snapshot, chunks, older_id, newest_id, current_ids, ctx, config.severity)


def _document_families(chunks: dict[str, Chunk]) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for chunk_id, chunk in chunks.items():
        if chunk.title:
            key = f"title:{chunk.title.strip().lower()}"
        elif chunk.source:
            key = f"source:{_normalize_source_stem(chunk.source).strip().lower()}"
        else:
            continue  # no reliable grouping signal at all
        groups[key].append(chunk_id)
    return [ids for ids in groups.values() if len(ids) > 1]


def _normalize_source_stem(source: str) -> str:
    return _VERSION_MARKER_RE.sub("", source)


def _sort_key(chunk: Chunk) -> tuple[int, Any] | None:
    # Tiered: updated_at sorts first (more reliable than a free-text
    # version string), falling back to `version` as a plain string
    # (best-effort — "v10" < "v9" lexically, not handled). Neither ->
    # None, excluded from ordering rather than guessed at.
    if chunk.updated_at is not None:
        return (1, chunk.updated_at)
    if chunk.version is not None:
        return (0, chunk.version)
    return None


def _is_same_version(
    chunk: Chunk, newest: Chunk, sort_key: tuple[int, Any], newest_sort_key: tuple[int, Any]
) -> bool:
    if sort_key == newest_sort_key:
        return True
    # Same file and same explicit version, but timestamps that differ per
    # chunk (e.g. stamped at ingestion time).
    return chunk.version is not None and chunk.version == newest.version and chunk.source == newest.source


def _build_finding(
    snapshot: SnapshotReader,
    chunks: dict[str, Chunk],
    older_id: str,
    newest_id: str,
    current_ids: set[str],
    ctx: CheckContext,
    base_severity: Severity,
) -> Finding:
    severity = base_severity

    # Self-retrieval probe: query the live store with the stale chunk's own
    # embedding and check whether both versions come back together, meaning
    # a real query could retrieve the outdated one. Only escalates severity
    # when a live adapter is provided; otherwise still reports without it.
    if ctx.adapter is not None and ctx.collection is not None:
        query_vector = snapshot.vector(older_id)
        results = ctx.adapter.search(ctx.collection, query_vector, k=_SELF_RETRIEVAL_TOP_K)
        result_ids = {result_chunk.id for result_chunk, _score in results}
        if older_id in result_ids and current_ids & result_ids:
            severity = "error"

    return Finding(
        check="stale_versions",
        severity=severity,
        chunk_ids=[older_id, newest_id],
        message=f"Chunk {older_id!r} appears superseded by {newest_id!r} but is still in the collection",
        evidence={"older_id": older_id, "newest_id": newest_id},
        fingerprint=compute_fingerprint("stale_versions", [older_id, newest_id]),
    )
