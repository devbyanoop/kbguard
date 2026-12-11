"""Turns a `judge:` config section into what a litellm call needs. The one
place that knows about specific LLM providers: the judge and the ragas /
deepeval metrics all build their calls from a `ResolvedModel`."""

from dataclasses import dataclass
from typing import Any, get_args

from kbguard.config import JudgeConfig, JudgeProvider, resolve_env

# Retries (with backoff) for rate limits, timeouts and server errors.
NUM_RETRIES = 3


@dataclass(frozen=True)
class ProviderSpec:
    default_model: str
    api_key_env: str | None  # None for a local provider that needs no key


# Keyed by litellm's own model-string prefix for each provider.
PROVIDERS: dict[JudgeProvider, ProviderSpec] = {
    "openai": ProviderSpec("gpt-4o-mini", "OPENAI_API_KEY"),
    "anthropic": ProviderSpec("claude-haiku-5-5", "ANTHROPIC_API_KEY"),
    "groq": ProviderSpec("qwen/qwen3.8-27b", "GROQ_API_KEY"),
    "ollama": ProviderSpec("llama3", None),
}


@dataclass(frozen=True)
class ResolvedModel:
    model: str  # litellm model string, e.g. "anthropic/claude-haiku-5-5"
    api_key_env: str | None = None  # only when the config names one explicitly
    base_url: str | None = None

    def call_kwargs(self) -> dict[str, Any]:
        """Arguments for litellm.completion/acompletion. The key is read
        here, at call time, never at config load. Without an explicit
        api_key_env, litellm reads the provider's usual variable itself."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            # Newer Claude and GPT-5 models reject sampling parameters
            # such as temperature; drop them instead of failing.
            "drop_params": True,
            "num_retries": NUM_RETRIES,
        }
        if self.api_key_env is not None:
            kwargs["api_key"] = resolve_env(self.api_key_env)
        if self.base_url is not None:
            kwargs["api_base"] = self.base_url
        return kwargs

    def expected_key_env(self) -> str | None:
        """The environment variable this model most likely needs — used for
        error hints."""
        if self.api_key_env is not None:
            return self.api_key_env
        prefix = self.model.partition("/")[0]
        for name, spec in PROVIDERS.items():
            if name == prefix:
                return spec.api_key_env
        return None


def resolve_model(config: JudgeConfig) -> ResolvedModel:
    model = config.model
    if config.provider is not None:
        model = model or PROVIDERS[config.provider].default_model
        # Only skip the prefix if it's already this provider's: Groq model
        # names such as "openai/gpt-oss-120b" contain a slash of their own.
        if not model.startswith(f"{config.provider}/"):
            model = f"{config.provider}/{model}"
    assert model is not None  # JudgeConfig requires provider or model
    return ResolvedModel(model=model, api_key_env=config.api_key_env, base_url=config.base_url)


def resolved_model_of(judge: Any) -> ResolvedModel:
    """The full call settings behind a JudgeLike. A judge that only exposes
    `model` (e.g. a test fake) gets default settings."""
    llm = getattr(judge, "llm", None)
    return llm if isinstance(llm, ResolvedModel) else ResolvedModel(judge.model)


def override_judge(config: JudgeConfig | None, provider: str | None, model: str | None) -> JudgeConfig:
    """Applies --provider/--model on top of the config's `judge:` section."""
    data: dict[str, Any] = config.model_dump() if config is not None else {}
    # The old model, key variable and URL all belong to the old provider.
    reset = {"model": None, "api_key_env": None, "base_url": None}

    if provider is not None:
        if provider != data.get("provider"):
            data.update(reset, provider=provider)
    elif model is not None:
        prefix = model.partition("/")[0]
        current = data.get("provider")
        if current is not None and prefix != current and prefix in get_args(JudgeProvider):
            # e.g. --model openai/gpt-4o-mini over `provider: anthropic`
            data.update(reset, provider=None)

    if model is not None:
        data["model"] = model
    return JudgeConfig.model_validate(data)
