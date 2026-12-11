from pathlib import Path

import chromadb
import pytest
from typer.testing import CliRunner

from kbguard.cli import app
from kbguard.judge.client import JudgeError


def _write_config(tmp_path: Path, collection: str = "demo", judge: str = "") -> Path:
    store = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(store))
    client.get_or_create_collection("demo", embedding_function=None).upsert(
        ids=["a"], documents=["hello"], embeddings=[[1.0, 0.0]]
    )
    config = tmp_path / "kbguard.yaml"
    config.write_text(
        f"store:\n  adapter: chroma\n  settings: {{path: '{store.as_posix()}'}}\n"
        f"  collection: {collection}\n{judge}",
        encoding="utf-8",
    )
    return config


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".kbguard").mkdir()


def test_doctor_passes_with_a_reachable_store_and_no_judge(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["doctor", "--config", str(_write_config(tmp_path))])

    assert result.exit_code == 0, result.output
    assert "has 1 chunks" in result.output
    assert "[skip] judge" in result.output


def test_doctor_fails_for_a_missing_collection(tmp_path: Path) -> None:
    config = _write_config(tmp_path, collection="nope")

    result = CliRunner().invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 1
    assert "[fail] store" in result.output


def test_doctor_checks_the_judge_chosen_by_the_provider_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinged: list[str] = []
    monkeypatch.setattr("kbguard.cli.JudgeClient.ping", lambda self: pinged.append(self.model))
    config = _write_config(tmp_path)

    result = CliRunner().invoke(app, ["doctor", "--config", str(config), "--provider", "anthropic"])

    assert result.exit_code == 0, result.output
    assert pinged == ["anthropic/claude-haiku-5-5"]


def test_doctor_names_the_key_variable_when_the_judge_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(self: object) -> None:
        raise JudgeError("invalid key")

    monkeypatch.setattr("kbguard.cli.JudgeClient.ping", _fail)
    config = _write_config(tmp_path, judge="judge:\n  provider: openai\n")

    result = CliRunner().invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 1
    assert "[fail] judge: invalid key" in result.output
    assert "OPENAI_API_KEY" in result.output


def test_cli_loads_keys_from_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KBGUARD_DOTENV_PROBE", "")  # so monkeypatch restores it afterwards
    monkeypatch.delenv("KBGUARD_DOTENV_PROBE")
    (tmp_path / ".env").write_text("KBGUARD_DOTENV_PROBE=from-file\n", encoding="utf-8")
    seen: list[str] = []

    def _record(self: object) -> None:
        import os

        seen.append(os.environ.get("KBGUARD_DOTENV_PROBE", ""))

    monkeypatch.setattr("kbguard.cli.JudgeClient.ping", _record)

    CliRunner().invoke(app, ["doctor", "--config", str(_write_config(tmp_path)), "--provider", "openai"])

    assert seen == ["from-file"]
