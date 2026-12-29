"""`scan` running third-party checks listed under checks.plugins."""

import json
from collections.abc import Iterator
from pathlib import Path

import chromadb
import pytest
from typer.testing import CliRunner

from kbguard import registry
from kbguard.checks.base import CheckContext
from kbguard.ingest.snapshot import SnapshotReader
from kbguard.models import Finding, compute_fingerprint


class _BannedPhraseCheck:
    name = "banned_phrases"
    default_severity = "warn"

    def run(self, snapshot: SnapshotReader, ctx: CheckContext) -> Iterator[Finding]:
        for chunk in snapshot.chunks():
            for phrase in ctx.config.phrases:
                if phrase in chunk.text:
                    yield Finding(
                        check=self.name,
                        severity=ctx.config.severity,
                        chunk_ids=[chunk.id],
                        message=f"banned phrase {phrase!r}",
                        evidence={"phrase": phrase},
                        fingerprint=compute_fingerprint(self.name, [chunk.id], identity_keys=[phrase]),
                    )


@pytest.fixture(autouse=True)
def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def load_check(name: str) -> type:
        return _BannedPhraseCheck if name == "banned_phrases" else registry.load_check(name)

    monkeypatch.setattr("kbguard.cli.load_check", load_check)


def _scan(tmp_path: Path, plugins: str) -> tuple[int, str]:
    from kbguard.cli import app

    store = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(store))
    client.get_or_create_collection("demo", embedding_function=None).upsert(
        ids=["a"], documents=["lorem ipsum dolor"], embeddings=[[1.0, 0.0]]
    )
    config = tmp_path / "kbguard.yaml"
    config.write_text(
        f"store:\n  adapter: chroma\n  settings: {{path: '{store.as_posix()}'}}\n  collection: demo\n"
        "checks:\n  duplicates: {enabled: false}\n  chunking_damage: {enabled: false}\n"
        f"{plugins}",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["scan", "--collection", "demo", "--config", str(config)])
    return result.exit_code, result.output


def _findings(tmp_path: Path) -> list[dict]:
    [results] = (tmp_path / ".kbguard" / "snapshots").glob("*/results.json")
    return json.loads(results.read_text())["findings"]


def test_a_plugin_check_runs_with_its_own_settings(tmp_path: Path) -> None:
    code, output = _scan(
        tmp_path, "  plugins:\n    banned_phrases: {phrases: [lorem], severity: error}\n"
    )

    assert code == 0, output
    assert [(f["check"], f["severity"]) for f in _findings(tmp_path)] == [("banned_phrases", "error")]


def test_a_disabled_plugin_check_does_not_run(tmp_path: Path) -> None:
    code, output = _scan(
        tmp_path, "  plugins:\n    banned_phrases: {enabled: false, phrases: [lorem]}\n"
    )

    assert code == 0, output
    assert _findings(tmp_path) == []


def test_an_unknown_plugin_name_is_a_clean_error(tmp_path: Path) -> None:
    code, output = _scan(tmp_path, "  plugins:\n    no_such_check: {}\n")

    assert code == 1
    assert "No check named 'no_such_check'" in output


def test_a_builtin_check_cannot_be_listed_as_a_plugin(tmp_path: Path) -> None:
    code, output = _scan(tmp_path, "  plugins:\n    duplicates: {}\n")

    assert code == 1
    assert "built-in" in output


def test_secrets_never_reach_results_or_report(tmp_path: Path) -> None:
    secret = "AKIA" + "ABCDEFGH12345678"
    store = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(store))
    client.get_or_create_collection("demo", embedding_function=None).upsert(
        ids=["a"], documents=[f"deploy with {secret}"], embeddings=[[1.0, 0.0]]
    )
    config = tmp_path / "kbguard.yaml"
    config.write_text(
        f"store:\n  adapter: chroma\n  settings: {{path: '{store.as_posix()}'}}\n  collection: demo\n",
        encoding="utf-8",
    )
    from kbguard.cli import app

    result = CliRunner().invoke(app, ["scan", "--collection", "demo", "--config", str(config)])

    assert result.exit_code == 0, result.output
    assert "pii_secrets" in {f["check"] for f in _findings(tmp_path)}
    for output in (tmp_path / ".kbguard" / "snapshots").glob("*/*"):
        if output.suffix in (".json", ".html"):
            assert secret not in output.read_text(encoding="utf-8"), output.name
