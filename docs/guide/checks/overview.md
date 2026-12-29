# Knowledge-base checks: overview

The `Check` Protocol and plugin discovery are implemented and tested. All four v0.1 checks (`duplicates`, `stale_versions`, `chunking_damage`, `contradictions`) are built and verified against real data.

## What a check is

A check reads an already-written snapshot (not the live vector store directly) and yields zero or more `Finding`s. Every check implements:

```python
class Check(Protocol):
    name: str
    default_severity: Severity
    def run(self, snapshot: SnapshotReader, ctx: CheckContext) -> Iterator[Finding]: ...
```

Like adapters, checks are **plugins**, discoverable via the same `importlib.metadata` entry-point mechanism (`kbguard.checks` group, `kbguard.registry.load_check`/`list_available("checks")`) — so a third-party check is also "one file," no different in status from a built-in one. This also keeps an optional, heavy dependency honestly optional: `checks/duplicates.py` imports `faiss`/`datasketch` at module level, but that module is only ever imported the moment `load_check("duplicates")` actually runs — confirmed directly: importing `kbguard.registry` and even an adapter pulls in neither library; only loading the duplicates check does.

## Checks

| Check | Catches | Status |
| --- | --- | --- |
| [Duplicates](duplicates.md) | Exact and near-duplicate chunks | Done |
| [Stale versions](stale-versions.md) | Superseded document versions still live in the store | Done |
| [Chunking damage](chunking-damage.md) | Cut tables, orphan headings, broken sentences, oversized/undersized chunks, encoding noise | Done |
| [Contradictions](contradictions.md) | Conflicting numbers, dates, money, percentages, durations across sources | Done |
| [PII and secrets](pii-secrets.md) | Credentials and personal data stored in chunks | Done |

Dead-content, coverage-gap, and citation checks are explicitly **out of scope for v0.1** and planned for a later release.

## Finding identity (fingerprints)

Every `Finding` carries a `fingerprint` — a stable hash of the check name, the chunk ids involved, and whatever evidence keys that specific check says define its identity. This is what lets [`kbguard diff`](../diff-and-ci.md) tell new findings apart from ones that already existed, and what `kbguard.ignore.yaml` suppressions key on. `duplicates` uses this today (`identity_keys=["exact"]`/`["near"]`, so the same chunk pair caught both ways — which can't actually happen, see [Duplicates](duplicates.md) — would still get distinct fingerprints rather than colliding). `chunking_damage` keys on its `rule` evidence field (`identity_keys=["rule"]`), so a chunk flagged by two different rules (e.g. both `size` and `orphan_heading`) gets two distinct fingerprints, not one. `contradictions` keys on `[fact_type, subject]`, so two different kinds of conflict between the same two chunks (e.g. a money disagreement *and* a duration disagreement) get distinct fingerprints too.

## contradictions needs a judge — and is off by default until you set one

Unlike the other checks, `contradictions` can't do anything at all without a configured LLM judge: every candidate pair is judge-confirmed before being reported, never reported unconfirmed (see [Contradictions](contradictions.md)). So `checks.contradictions.enabled` defaults to `false` — the only check that does — matching this project's "judge-dependent features stay off until `judge:` is actually configured" principle (see [Configuration](../configuration.md)). Enabling it without a `judge:` section raises a clear `ContradictionsCheckError` at scan time, not a silent no-op.
