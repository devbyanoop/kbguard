import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from kbguard.checks.base import JudgeLike
from kbguard.ingest.snapshot import SnapshotReader
from kbguard.judge.client import JudgeBudgetExceeded
from kbguard.judge.parallel import map_in_order
from kbguard.models import Chunk

# Reproducible sampling across repeated generate() calls on the same
# snapshot. Not security-sensitive.
_SAMPLE_SEED = 0

_SCHEMA_HINT = '{"question": str}'

_CSV_COLUMNS = ["question", "expected_chunk_ids", "reference_answer", "approved"]


@dataclass
class GoldenRow:
    """One frozen, human-approved row, consumed by retrieval/target evals.
    Mirrors what freeze() writes to golden.jsonl."""

    id: str
    question: str
    expected_chunk_ids: list[str] = field(default_factory=list)
    reference_answer: str | None = None


def load_golden(path: Path) -> list[GoldenRow]:
    rows: list[GoldenRow] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(GoldenRow(**json.loads(line)))
    return rows


def generate(snapshot: SnapshotReader, n: int, judge: JudgeLike, concurrency: int = 1) -> pd.DataFrame:
    """Samples up to n chunks and asks the judge to write one plausible,
    specific question per chunk. Returns a review DataFrame rather than a
    written file, keeping this pure and testable. `approved` is always
    False — this step must never auto-approve anything.
    """
    chunks = list(snapshot.chunks())
    sample = random.Random(_SAMPLE_SEED).sample(chunks, k=min(n, len(chunks)))

    def ask(chunk: Chunk) -> dict[str, Any]:
        prompt = (
            "Write one specific, answerable question whose answer is directly stated in this text. "
            "Don't ask something answerable without it.\n\n"
            f"Text: {chunk.text!r}"
        )
        try:
            return judge.ask_json(prompt, _SCHEMA_HINT)
        except JudgeBudgetExceeded:
            return {}

    rows: list[dict[str, Any]] = []
    for chunk, response in zip(sample, map_in_order(ask, sample, concurrency), strict=True):
        question = response.get("question")
        if not question:
            continue  # a judge that returns no usable question for this chunk is simply skipped
        rows.append(
            {
                "question": question,
                "expected_chunk_ids": chunk.id,
                "reference_answer": "",
                "approved": False,
            }
        )

    # no-any-return needed on some pandas-stubs versions, not others —
    # unused-ignore tolerates whichever resolves in a given environment.
    return pd.DataFrame(rows, columns=_CSV_COLUMNS)  # type: ignore[no-any-return, unused-ignore]


def _is_approved(value: Any) -> bool:
    # A reviewer leaving `approved` blank on some rows is normal, but that
    # makes pandas infer a mixed object dtype and `df[df["approved"]]`
    # raises on NaN. Parsed explicitly instead of trusting dtype inference.
    if pd.isna(value):
        return False
    return str(value).strip().lower() == "true"


def freeze(csv_path: Path, out_path: Path) -> None:
    """Filters a reviewed CSV down to approved rows, assigns each a stable
    id, and writes evals/golden.jsonl.

    id = sha256(question)[:16] — stable across repeated freezes without
    needing to track ids anywhere in between.
    """
    df = pd.read_csv(csv_path)
    approved = df[df["approved"].apply(_is_approved)]

    with out_path.open("w", encoding="utf-8") as f:
        for _, row in approved.iterrows():
            question = str(row["question"])
            reference_answer = None if pd.isna(row["reference_answer"]) else str(row["reference_answer"])
            expected_chunk_ids = [s.strip() for s in str(row["expected_chunk_ids"]).split(",") if s.strip()]

            record = {
                "id": hashlib.sha256(question.encode("utf-8")).hexdigest()[:16],
                "question": question,
                "expected_chunk_ids": expected_chunk_ids,
                "reference_answer": reference_answer,
            }
            f.write(json.dumps(record) + "\n")
