"""One real call per hosted provider. Each skips unless that provider's key
is set (in the environment or .env) and usable."""

import os
from pathlib import Path

import pytest

from kbguard.config import JudgeConfig
from kbguard.judge.cache import JudgeCache
from kbguard.judge.client import JudgeClient, JudgeError
from kbguard.judge.providers import PROVIDERS, resolve_model


@pytest.mark.parametrize("provider", ["openai", "anthropic", "groq"])
def test_default_model_answers(provider: str, tmp_path: Path) -> None:
    pytest.importorskip("litellm")
    key_env = PROVIDERS[provider].api_key_env
    assert key_env is not None
    if not os.environ.get(key_env):
        pytest.skip(f"{key_env} not set — see .env.example")

    llm = resolve_model(JudgeConfig(provider=provider))
    try:
        JudgeClient(llm.model, JudgeCache(tmp_path / "c.sqlite")).ping()
    except JudgeError as exc:
        pytest.skip(f"{llm.model} not usable with the configured key: {exc}")
