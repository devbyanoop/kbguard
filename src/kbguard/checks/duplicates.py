from collections import defaultdict
from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import numpy as np

from kbguard.checks.base import CheckContext
from kbguard.config import DuplicatesCheckConfig
from kbguard.ingest.snapshot import SnapshotReader
from kbguard.models import Chunk, Finding, Severity, compute_fingerprint

if TYPE_CHECKING:
    from datasketch import MinHash

# Nearest neighbors examined per chunk before thresholding — bounds ANN
# search cost; no current corpus has more than 50 mutual near-duplicates.
_ANN_TOP_K = 50


class DuplicatesCheckError(Exception):
    """Raised when near-duplicate detection needs `faiss`/`datasketch`
    (the `dedup` extra) and it isn't installed. Exact-duplicate detection
    (text-hash matching) always works without it — this is raised lazily
    where it's actually needed, not at module import time."""


class _UnionFind:
    """Standard disjoint-set structure, used to merge a transitive chain of
    near-duplicate pairs (A~B, B~C) into one cluster instead of reporting
    two separate pairwise findings that share a chunk."""

    def __init__(self, items: list[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[ra] = rb


class DuplicatesCheck:
    name = "duplicates"
    default_severity: Severity = "warn"

    def run(self, snapshot: SnapshotReader, ctx: CheckContext) -> Iterator[Finding]:
        config = cast(DuplicatesCheckConfig, ctx.config)
        if not config.enabled:
            return

        chunks = {c.id: c for c in snapshot.chunks()}
        if len(chunks) < 2:
            return

        exact_clusters = _exact_duplicate_clusters(chunks)
        exact_ids = {cid for cluster in exact_clusters for cid in cluster}
        for cluster in exact_clusters:
            yield _build_finding(chunks, cluster, "exact", config.severity)

        vectors_by_id = dict(snapshot.vectors())
        near_clusters = _near_duplicate_clusters(
            chunks, vectors_by_id, config.cosine, config.minhash_jaccard, exclude_ids=exact_ids
        )
        for cluster in near_clusters:
            yield _build_finding(chunks, cluster, "near", config.severity)


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _exact_duplicate_clusters(chunks: dict[str, Chunk]) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for chunk_id, chunk in chunks.items():
        groups[_normalize_text(chunk.text)].append(chunk_id)
    return [sorted(ids) for ids in groups.values() if len(ids) > 1]


def _word_minhash(text: str, num_perm: int = 128) -> "MinHash":
    # Word-set Jaccard (unigrams), not word trigrams — trigrams scored 0.0
    # on a reworded near-duplicate pair (synonym swaps break nearly every
    # trigram); word-set Jaccard scored ~0.47 with good margin over unrelated text.
    try:
        from datasketch import MinHash
    except ImportError as exc:
        raise DuplicatesCheckError(
            'near-duplicate detection needs the \'dedup\' extra: pip install "kbguard[dedup]"'
        ) from exc
    m = MinHash(num_perm=num_perm)
    for word in set(text.lower().split()):
        m.update(word.encode("utf-8"))
    return m


def _near_duplicate_clusters(
    chunks: dict[str, Chunk],
    vectors_by_id: dict[str, list[float]],
    cosine_threshold: float,
    jaccard_threshold: float,
    exclude_ids: set[str],
) -> list[list[str]]:
    # Exact duplicates are excluded upfront rather than deduplicated after
    # — they'd trivially pass both near-duplicate thresholds and get
    # reported twice otherwise.
    candidate_ids = [cid for cid in chunks if cid not in exclude_ids and cid in vectors_by_id]
    if len(candidate_ids) < 2:
        return []

    try:
        import faiss
    except ImportError as exc:
        raise DuplicatesCheckError(
            'near-duplicate detection needs the \'dedup\' extra: pip install "kbguard[dedup]"'
        ) from exc

    dim = len(vectors_by_id[candidate_ids[0]])
    matrix = np.array([vectors_by_id[cid] for cid in candidate_ids], dtype=np.float32)
    faiss.normalize_L2(matrix)  # so inner product == cosine similarity

    index = faiss.IndexFlatIP(dim)
    index.add(matrix)

    k = min(len(candidate_ids), _ANN_TOP_K)
    similarities, neighbor_indices = index.search(matrix, k)

    minhashes = {cid: _word_minhash(chunks[cid].text) for cid in candidate_ids}

    uf = _UnionFind(candidate_ids)
    paired_ids: set[str] = set()
    seen_pairs: set[frozenset[str]] = set()
    for i, chunk_id in enumerate(candidate_ids):
        for similarity, j in zip(similarities[i], neighbor_indices[i], strict=True):
            if j < 0 or j == i or similarity < cosine_threshold:
                continue
            other_id = candidate_ids[j]
            pair_key = frozenset({chunk_id, other_id})
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Both signals required — cosine alone flags same-topic,
            # differently-worded chunks as duplicates. A stale-version pair
            # scoring 0.852 Jaccard but only 0.707 cosine is correctly
            # excluded by requiring both.
            if minhashes[chunk_id].jaccard(minhashes[other_id]) >= jaccard_threshold:
                uf.union(chunk_id, other_id)
                paired_ids.add(chunk_id)
                paired_ids.add(other_id)

    clusters: dict[str, list[str]] = defaultdict(list)
    for chunk_id in paired_ids:
        clusters[uf.find(chunk_id)].append(chunk_id)
    return [sorted(members) for members in clusters.values() if len(members) > 1]


def _build_finding(chunks: dict[str, Chunk], cluster: list[str], duplicate_type: str, base_severity: Severity) -> Finding:
    # Walrus so mypy can narrow `str | None` to `str` once, across both uses.
    sources = sorted({s for cid in cluster if (s := chunks[cid].source) is not None})
    # Duplicates across sources are always "error" — more significant
    # (real copy-pasted content) than duplicates within one document.
    severity: Severity = "error" if len(sources) >= 2 else base_severity

    message = f"{len(cluster)} chunks are {duplicate_type} duplicates"
    if len(sources) >= 2:
        message += f" across sources: {', '.join(sources)}"

    return Finding(
        check="duplicates",
        severity=severity,
        chunk_ids=cluster,
        message=message,
        evidence={"duplicate_type": duplicate_type, "sources": sources},
        fingerprint=compute_fingerprint("duplicates", cluster, identity_keys=[duplicate_type]),
    )
