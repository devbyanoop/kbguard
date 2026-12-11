from pathlib import Path

import pytest
from typer.testing import CliRunner

from kbguard.cli import app
from kbguard.config import KBGuardConfig
from kbguard.starter_config import ADAPTERS


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("provider", [None, "anthropic"])
def test_every_starter_config_is_valid(adapter: str, provider: str | None) -> None:
    args = ["init", "--adapter", adapter, "--collection", "my docs: v2"]
    if provider is not None:
        args += ["--provider", provider]

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    config = KBGuardConfig.from_yaml(Path("kbguard.yaml"))
    assert config.store.adapter == adapter
    assert config.store.collection == "my docs: v2"
    assert config.checks.contradictions.enabled is (provider is not None)
    assert (config.judge.provider if config.judge else None) == provider


def test_init_will_not_overwrite_without_force() -> None:
    Path("kbguard.yaml").write_text("mine", encoding="utf-8")

    refused = CliRunner().invoke(app, ["init"])

    assert refused.exit_code == 1
    assert Path("kbguard.yaml").read_text(encoding="utf-8") == "mine"

    forced = CliRunner().invoke(app, ["init", "--force"])

    assert forced.exit_code == 0, forced.output
    assert Path("kbguard.yaml").read_text(encoding="utf-8") != "mine"


@pytest.mark.parametrize("args", [["--adapter", "nope"], ["--provider", "nope"]])
def test_init_rejects_unknown_choices_without_writing(args: list[str]) -> None:
    result = CliRunner().invoke(app, ["init", *args])

    assert result.exit_code == 1
    assert "nope" in result.output
    assert not Path("kbguard.yaml").exists()
