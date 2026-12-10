from pathlib import Path

from pydantic import BaseModel, Field

from kbguard.models import EvalResult, Finding, Snapshot


class ScanResults(BaseModel):
    """The one JSON-serializable structure combining a scan's snapshot
    metadata, health score, findings, and eval results into a single
    output artifact. pydantic, not dataclasses.asdict(): this is a real
    output boundary (written to disk, read back by `kbguard report`,
    possibly consumed by a client's own tooling), unlike models.py's
    plain dataclasses, which nothing outside this process reads directly.
    """

    snapshot: Snapshot
    health: int
    findings: list[Finding] = Field(default_factory=list)
    eval_results: list[EvalResult] = Field(default_factory=list)

    def to_json(self, path: Path) -> None:
        # model_dump_json() preserves field declaration order
        # deterministically, so identical input produces byte-identical
        # JSON — matters if this is ever committed and diffed.
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "ScanResults":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
