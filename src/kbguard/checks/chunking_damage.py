from collections.abc import Iterator
from typing import cast

from kbguard.checks.base import CheckContext
from kbguard.config import ChunkingDamageCheckConfig
from kbguard.ingest.snapshot import SnapshotReader
from kbguard.models import Chunk, Finding, Severity, compute_fingerprint

# A repeated line is only flagged as leaked boilerplate (header/footer) if
# it reads as genuine prose: short lines are never flagged (code/config/
# REPL lines are almost always under 20 chars), and longer lines need most
# tokens to look like plain words, not brackets/equals/backticks. A
# dictionary-free heuristic with known false negatives (e.g. relative
# imports, RST fields) — not chased further with more special cases.
_BOILERPLATE_MIN_LINE_LENGTH = 20
_BOILERPLATE_MIN_WORD_RATIO = 0.8
_SENTENCE_PUNCTUATION = ".,;:!?'\""


def _looks_like_boilerplate_candidate(line: str) -> bool:
    if len(line) < _BOILERPLATE_MIN_LINE_LENGTH:
        return False
    words = line.split()
    if not words:
        return False
    word_like = sum(1 for w in words if w.strip(_SENTENCE_PUNCTUATION).isalpha())
    return (word_like / len(words)) >= _BOILERPLATE_MIN_WORD_RATIO


# Whitespace-split word count, not a real tokenizer — kept cheap and
# dependency-free; each finding's evidence states "approx" explicitly.
def _approx_token_count(text: str) -> int:
    return len(text.split())


# Fraction of control characters (excluding whitespace) treated as
# encoding noise — a common bad-PDF-extraction artifact. Not empirically
# calibrated against a real corpus; revisit if false positives turn up.
_CONTROL_CHAR_RATIO_THRESHOLD = 0.01

_HEADING_MAX_WORDS = 8
_HEADING_MAX_CHARS = 60
_HEADING_TERMINAL_PUNCTUATION = (".", "!", "?", ":", ";", ",")

# Self-retrieval-style overlap check for "broken sentence": how many
# trailing/leading words to compare between a chunk and its predecessor.
_OVERLAP_WINDOW = 5


class ChunkingDamageCheck:
    name = "chunking_damage"
    default_severity: Severity = "warn"

    def run(self, snapshot: SnapshotReader, ctx: CheckContext) -> Iterator[Finding]:
        config = cast(ChunkingDamageCheckConfig, ctx.config)
        if not config.enabled:
            return

        chunks = {c.id: c for c in snapshot.chunks()}
        predecessors = _predecessor_index(chunks)

        for chunk in chunks.values():
            yield from _check_size(chunk, config, config.severity)
            yield from _check_split_table(chunk, config.severity)
            yield from _check_orphan_heading(chunk, config.severity)
            yield from _check_broken_sentence(chunk, predecessors.get(chunk.id), config.severity)
            yield from _check_missing_metadata(chunk, config, config.severity)
            yield from _check_encoding_noise(chunk, config.severity)


def _finding(chunk: Chunk, rule: str, message: str, severity: Severity, **evidence: object) -> Finding:
    return Finding(
        check="chunking_damage",
        severity=severity,
        chunk_ids=[chunk.id],
        message=message,
        evidence={"rule": rule, **evidence},
        fingerprint=compute_fingerprint("chunking_damage", [chunk.id], identity_keys=[rule]),
    )


def _check_size(chunk: Chunk, config: ChunkingDamageCheckConfig, severity: Severity) -> Iterator[Finding]:
    count = _approx_token_count(chunk.text)
    if count < config.min_tokens:
        yield _finding(
            chunk, "size", f"Chunk has ~{count} words, below min_tokens={config.min_tokens}", severity,
            approx_word_count=count, min_tokens=config.min_tokens,
        )
    elif count > config.max_tokens:
        yield _finding(
            chunk, "size", f"Chunk has ~{count} words, above max_tokens={config.max_tokens}", severity,
            approx_word_count=count, max_tokens=config.max_tokens,
        )


def _check_split_table(chunk: Chunk, severity: Severity) -> Iterator[Finding]:
    lines = [line.strip() for line in chunk.text.splitlines() if line.strip()]
    if not lines:
        return

    last = lines[-1]
    if last.startswith("|") and not last.endswith("|"):
        yield _finding(chunk, "split_table", "Chunk ends with a table row cut off mid-row", severity, edge="end")
        return  # one finding per chunk for this rule is enough

    first = lines[0]
    if first.endswith("|") and not first.startswith("|"):
        yield _finding(
            chunk, "split_table", "Chunk starts with what looks like the tail of a cut-off table row",
            severity, edge="start",
        )


def _looks_like_heading(line: str) -> bool:
    if line.startswith("#"):
        return True
    if "|" in line:
        # A pipe is a table-row signal, not a heading signal — without this
        # a cut-off table row could double as a false orphan_heading too.
        return False
    if len(line) > _HEADING_MAX_CHARS or line.endswith(_HEADING_TERMINAL_PUNCTUATION):
        return False
    words = line.split()
    if not (1 <= len(words) <= _HEADING_MAX_WORDS):
        return False
    return all(word[0].isupper() for word in words if word[0].isalpha())


def _check_orphan_heading(chunk: Chunk, severity: Severity) -> Iterator[Finding]:
    lines = [line.strip() for line in chunk.text.splitlines() if line.strip()]
    if not lines:
        return

    if len(lines) == 1 and _looks_like_heading(lines[0]):
        yield _finding(chunk, "orphan_heading", "Chunk is only a heading, with no content", severity)
    elif len(lines) > 1 and _looks_like_heading(lines[-1]):
        yield _finding(chunk, "orphan_heading", "Chunk ends with a heading and no following content", severity)


def _starts_mid_sentence(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    if stripped.startswith("..."):
        return True
    return stripped[0].islower()


def _has_overlap_with_predecessor(predecessor: Chunk, chunk: Chunk) -> bool:
    pred_tail = {w.lower().strip(".,;:!?") for w in predecessor.text.split()[-_OVERLAP_WINDOW:]}
    this_head = {w.lower().strip(".,;:!?") for w in chunk.text.split()[:_OVERLAP_WINDOW]}
    return bool(pred_tail & this_head)


def _predecessor_index(chunks: dict[str, Chunk]) -> dict[str, Chunk]:
    """Maps chunk id -> the chunk immediately before it (same source, one
    lower position). Missing from the dict if no such predecessor exists —
    treated downstream as "can't confirm overlap", not "definitely none"."""
    by_source_position = {
        (chunk.source, chunk.position): chunk
        for chunk in chunks.values()
        if chunk.source is not None and chunk.position is not None
    }
    predecessors: dict[str, Chunk] = {}
    for chunk in chunks.values():
        if chunk.source is None or chunk.position is None:
            continue
        predecessor = by_source_position.get((chunk.source, chunk.position - 1))
        if predecessor is not None:
            predecessors[chunk.id] = predecessor
    return predecessors


def _check_broken_sentence(chunk: Chunk, predecessor: Chunk | None, severity: Severity) -> Iterator[Finding]:
    if not _starts_mid_sentence(chunk.text):
        return
    # Real overlap with the predecessor means intentional sliding-window
    # chunking, not damage. No predecessor means it can't be confirmed either way.
    if predecessor is not None and _has_overlap_with_predecessor(predecessor, chunk):
        return
    yield _finding(
        chunk, "broken_sentence", "Chunk starts mid-sentence with no overlap from a previous chunk", severity
    )


def _check_missing_metadata(chunk: Chunk, config: ChunkingDamageCheckConfig, severity: Severity) -> Iterator[Finding]:
    missing = [field for field in config.required_metadata if getattr(chunk, field, None) is None]
    if missing:
        yield _finding(
            chunk, "missing_metadata", f"Chunk is missing required field(s): {', '.join(missing)}",
            severity, missing_fields=missing,
        )


def _check_encoding_noise(chunk: Chunk, severity: Severity) -> Iterator[Finding]:
    text = chunk.text
    if not text:
        return

    control_count = sum(1 for c in text if ord(c) < 32 and c not in "\n\t\r")
    if control_count / len(text) > _CONTROL_CHAR_RATIO_THRESHOLD:
        yield _finding(
            chunk, "encoding_noise", f"Chunk has {control_count} control character(s) — possible extraction artifact",
            severity, control_char_count=control_count,
        )
        return  # one encoding_noise finding per chunk is enough

    # Repeated line within one chunk, a crude proxy for leaked boilerplate.
    # Only catches repetition within a single chunk, not across chunks.
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 3]
    seen: set[str] = set()
    for line in lines:
        if line in seen:
            if _looks_like_boilerplate_candidate(line):
                yield _finding(
                    chunk, "encoding_noise", f"Line repeats within the chunk: {line!r}", severity, line=line
                )
                return
            continue  # a repeated code/REPL/filename/separator line isn't boilerplate -- keep scanning
        seen.add(line)
