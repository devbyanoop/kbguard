from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from kbguard.adapters.base import VectorStoreAdapter
from kbguard.ingest.snapshot import SnapshotReader
from kbguard.models import Finding, Severity


class JudgeLike(Protocol):
    """Structural type for CheckContext.judge, matched by the real
    JudgeClient — lets tests pass a lightweight fake judge instead.

    `model` is required (not just `ask_json`) because ragas/deepeval
    plugins need the pinned model id to build their own LLM wrapper —
    they don't go through JudgeCache/ask_json's retry logic.
    """

    model: str

    def ask_json(self, prompt: str, schema_hint: str) -> dict[str, Any]: ...


@dataclass
class CheckContext:
    """Everything a Check's run() might need beyond the snapshot itself.

    `config` is the check's own resolved config sub-object — typed Any
    since this is shared infrastructure; each check casts it to its own type.

    `adapter`/`collection` are only set for checks that query the live
    store directly (e.g. stale_versions' self-retrieval probe). `judge` is
    only set for checks that confirm candidates with an LLM.
    """

    config: Any
    adapter: VectorStoreAdapter | None = None
    collection: str | None = None
    judge: JudgeLike | None = None
    concurrency: int = 1  # judge calls a check may have in flight at once


class Check(Protocol):
    """Same Protocol pattern as VectorStoreAdapter — structural typing,
    discovered via registry.py's entry-point mechanism."""

    name: str
    default_severity: Severity

    def run(self, snapshot: SnapshotReader, ctx: CheckContext) -> Iterator[Finding]: ...
