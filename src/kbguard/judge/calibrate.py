import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kbguard.checks.base import JudgeLike

# A calibration row is deliberately generic, not tied to the
# contradictions check's {"conflict": bool, ...} schema — it records
# which JSON key of the judge's response holds its decision ("key"):
#   {"prompt": str, "schema_hint": str, "key": str, "human_label": Any}


@dataclass
class CalibrationResult:
    agreement: float  # plain fraction of labels where judge == human
    kappa: float  # Cohen's kappa -- agreement corrected for chance
    model: str
    n: int
    created_at: datetime


def calibrate(labels_path: Path, judge: JudgeLike, out_path: Path) -> CalibrationResult:
    """Scores every row of a human-labeled calibration set with the judge,
    reports plain agreement and Cohen's kappa, and writes the result to
    `out_path` (.kbguard/calibration.json). `calibrate` is the only thing
    that writes this file; `eval` only ever reads it.
    """
    rows = _load_labels(labels_path)
    if not rows:
        raise ValueError(f"no calibration labels found in {labels_path}")

    judge_labels: list[Any] = []
    human_labels: list[Any] = []
    for row in rows:
        response = judge.ask_json(row["prompt"], row["schema_hint"])
        judge_labels.append(response.get(row["key"]))
        human_labels.append(row["human_label"])

    agreement = sum(1 for j, h in zip(judge_labels, human_labels, strict=True) if j == h) / len(rows)
    kappa = _cohen_kappa(human_labels, judge_labels)

    result = CalibrationResult(
        agreement=agreement, kappa=kappa, model=judge.model, n=len(rows), created_at=datetime.now(timezone.utc)
    )
    _write_result(result, out_path)
    return result


def _load_labels(labels_path: Path) -> list[dict[str, Any]]:
    rows = []
    with labels_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cohen_kappa(human_labels: list[Any], judge_labels: list[Any]) -> float:
    import math

    from sklearn.metrics import cohen_kappa_score

    # NaN replaced by hand rather than sklearn's replace_undefined_by
    # kwarg — that needs scikit-learn 1.9+, which drops Python 3.10
    # support, and this project supports 3.10+. NaN only occurs when
    # kappa is mathematically undefined (e.g. every human label
    # identical); 0.0 is a safer gate default than a NaN reaching
    # calibration.json.
    kappa = float(cohen_kappa_score(human_labels, judge_labels))
    return 0.0 if math.isnan(kappa) else kappa


def _write_result(result: CalibrationResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "agreement": result.agreement,
        "kappa": result.kappa,
        "model": result.model,
        "n": result.n,
        "created_at": result.created_at.isoformat(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
