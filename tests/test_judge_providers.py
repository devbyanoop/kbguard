import sys
import types
from pathlib import Path

import pytest
from pydantic import ValidationError

from kbguard.config import ConfigError, JudgeConfig
from kbguard.judge.cache import JudgeCache
from kbguard.judge.client import JudgeClient
from kbguard.judge.providers import (
    ResolvedModel,
    override_judge,
    resolve_model,
    resolved_model_of,
)


def _install_fake_litellm(monkeypatch: pytest.MonkeyPatch, content: str) -> list[dict]:
    calls: list[dict] = []

    def completion(**kwargs: object) -> object:
        calls.append(kwargs)
        message = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    module = types.ModuleType("litellm")
    module.completion = completion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", module)
    return calls


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("openai", "openai/gpt-4o-mini"),
        ("anthropic", "anthropic/claude-haiku-5-5"),
        ("groq", "groq/qwen/qwen3.8-27b"),
        ("ollama", "ollama/llama3"),
    ],
)
def test_each_provider_has_a_default_model(provider: str, expected: str) -> None:
    assert resolve_model(JudgeConfig(provider=provider)).model == expected


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("anthropic", "claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        ("anthropic", "anthropic/claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        # Groq hosts models whose own names contain a slash.
        ("groq", "openai/gpt-oss-120b", "groq/openai/gpt-oss-120b"),
    ],
)
def test_provider_prefixes_the_model_once(provider: str, model: str, expected: str) -> None:
    assert resolve_model(JudgeConfig(provider=provider, model=model)).model == expected


@pytest.mark.parametrize("model", ["gpt-4o-mini", "groq/qwen/qwen3.8-27b", "xai/grok-4.5"])
def test_model_string_without_provider_is_passed_through(model: str) -> None:
    assert resolve_model(JudgeConfig(model=model)).model == model


def test_judge_config_needs_provider_or_model() -> None:
    with pytest.raises(ValidationError, match="provider"):
        JudgeConfig()


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        JudgeConfig(provider="opnai")


def test_call_kwargs_leave_the_key_to_litellm_by_default() -> None:
    kwargs = ResolvedModel("openai/gpt-4o-mini").call_kwargs()

    assert "api_key" not in kwargs
    assert "api_base" not in kwargs
    assert kwargs["drop_params"] is True
    assert kwargs["num_retries"] > 0


def test_call_kwargs_read_a_named_key_and_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_KEY", "test-value")

    kwargs = ResolvedModel("openai/x", api_key_env="MY_KEY", base_url="http://proxy.test").call_kwargs()

    assert kwargs["api_key"] == "test-value"
    assert kwargs["api_base"] == "http://proxy.test"


def test_a_missing_named_key_is_a_config_error_only_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MY_KEY", raising=False)
    llm = ResolvedModel("openai/x", api_key_env="MY_KEY")  # constructing is fine

    with pytest.raises(ConfigError, match="MY_KEY"):
        llm.call_kwargs()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("anthropic/claude-haiku-5-5", "ANTHROPIC_API_KEY"),
        ("openai/gpt-4o-mini", "OPENAI_API_KEY"),
        ("ollama/llama3", None),
    ],
)
def test_expected_key_env(model: str, expected: str | None) -> None:
    assert ResolvedModel(model).expected_key_env() == expected


_ANTHROPIC = JudgeConfig(
    provider="anthropic", model="claude-sonnet-5-5", api_key_env="WORK_KEY", min_agreement=0.9
)


def test_switching_provider_drops_the_old_providers_settings() -> None:
    judge = override_judge(_ANTHROPIC, "openai", None)

    assert resolve_model(judge) == ResolvedModel("openai/gpt-4o-mini")
    assert judge.min_agreement == 0.9  # not provider-specific, so kept


def test_overriding_only_the_model_keeps_provider_and_key() -> None:
    judge = override_judge(_ANTHROPIC, None, "claude-opus-5-5")

    assert resolve_model(judge) == ResolvedModel("anthropic/claude-opus-5-5", api_key_env="WORK_KEY")


def test_a_model_string_for_another_provider_replaces_the_provider() -> None:
    judge = override_judge(_ANTHROPIC, None, "openai/gpt-4o-mini")

    assert resolve_model(judge) == ResolvedModel("openai/gpt-4o-mini")


def test_override_works_without_a_judge_section() -> None:
    assert resolve_model(override_judge(None, "anthropic", None)).model == "anthropic/claude-haiku-5-5"


def test_resolved_model_of_prefers_the_judges_full_settings(tmp_path: Path) -> None:
    judge = JudgeClient("openai/x", JudgeCache(tmp_path / "c.sqlite"), base_url="http://proxy.test")

    assert resolved_model_of(judge).base_url == "http://proxy.test"
    assert resolved_model_of(types.SimpleNamespace(model="m")) == ResolvedModel("m")


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"conflict": true}\n```',
        'Here is my answer:\n{"conflict": true}',
    ],
)
def test_json_wrapped_in_extra_text_is_still_parsed(
    content: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fake_litellm(monkeypatch, content)
    judge = JudgeClient("anthropic/claude-haiku-5-5", JudgeCache(tmp_path / "c.sqlite"))

    assert judge.ask_json("p", "h") == {"conflict": True}
    assert len(calls) == 1


def test_base_url_and_key_reach_litellm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_litellm(monkeypatch, '{"ok": true}')
    monkeypatch.setenv("MY_KEY", "test-value")
    judge = JudgeClient(
        "openai/x", JudgeCache(tmp_path / "c.sqlite"), api_key_env="MY_KEY", base_url="http://proxy.test"
    )

    judge.ping()

    assert calls[0]["api_key"] == "test-value"
    assert calls[0]["api_base"] == "http://proxy.test"


def test_ping_always_makes_a_real_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_litellm(monkeypatch, '{"ok": true}')
    judge = JudgeClient("openai/x", JudgeCache(tmp_path / "c.sqlite"))

    judge.ping()
    judge.ping()

    assert len(calls) == 2
