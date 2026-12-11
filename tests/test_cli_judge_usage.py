"""How `scan` spends judge calls: caching, limits and dry runs."""

import sys
import time
import types
from pathlib import Path

import chromadb
import pytest
from typer.testing import CliRunner, Result

from kbguard.cli import app


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def llm_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def completion(**kwargs: object) -> object:
        calls.append(kwargs)
        message = types.SimpleNamespace(content='{"conflict": true, "explanation": "x"}')
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    module = types.ModuleType("litellm")
    module.completion = completion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", module)
    return calls


def _write_config(tmp_path: Path, judge_extra: str = "") -> Path:
    """Three documents that disagree with each other on a warranty length:
    three candidate pairs, so three judge calls."""
    store = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(store))
    client.get_or_create_collection("demo", embedding_function=None).upsert(
        ids=["a", "b", "c"],
        documents=[f"All electronics come with a {n}-year warranty." for n in (1, 2, 3)],
        embeddings=[[1.0, 0.0]] * 3,
        metadatas=[{"doc_id": name} for name in ("a.md", "b.md", "c.md")],
    )
    config = tmp_path / "kbguard.yaml"
    config.write_text(
        f"store:\n  adapter: chroma\n  settings: {{path: '{store.as_posix()}'}}\n  collection: demo\n"
        "metadata_map: {source: doc_id}\n"
        "checks:\n  duplicates: {enabled: false}\n  contradictions: {enabled: true}\n"
        f"judge:\n  model: openai/test-model\n{judge_extra}",
        encoding="utf-8",
    )
    return config


def _scan(config: Path, *extra: str) -> Result:
    result = CliRunner().invoke(app, ["scan", "--collection", "demo", "--config", str(config), *extra])
    assert result.exit_code == 0, result.output
    return result


def test_a_second_scan_of_unchanged_data_makes_no_new_judge_calls(
    tmp_path: Path, llm_calls: list[dict]
) -> None:
    config = _write_config(tmp_path)

    _scan(config)
    first = len(llm_calls)
    time.sleep(1.1)  # snapshot ids have one-second resolution
    _scan(config)

    assert first == 3
    assert len(llm_calls) == first
