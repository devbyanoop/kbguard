import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kbguard.models import Severity


class ConfigError(Exception):
    """Raised for config problems pydantic can't catch itself — e.g. a secret
    referenced by name in kbguard.yaml that isn't set in the environment."""


class _StrictModel(BaseModel):
    # Forbids unknown fields on every config model, so a typo'd key in
    # kbguard.yaml (e.g. "cosin" instead of "cosine") is a loud validation
    # error instead of a silently-ignored field.
    model_config = ConfigDict(extra="forbid")


class StoreConfig(_StrictModel):
    adapter: str
    # Adapter-specific connection settings (url, api_key_env, dbname, ...).
    # Deliberately untyped — each adapter validates its own `settings`
    # when connect(**settings) is called.
    settings: dict[str, Any] = Field(default_factory=dict)
    collection: str
    text_field: str | None = None  # for stores that keep chunk text in metadata


EmbeddingsProvider = Literal["sentence-transformers", "litellm"]


class EmbeddingsConfig(_StrictModel):
    reuse_stored: bool = True
    # Explicit, not inferred from `model`'s name — guessing wrong would
    # misroute to the hosted (litellm) path and leak text off-machine.
    provider: EmbeddingsProvider = "sentence-transformers"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"


class DuplicatesCheckConfig(_StrictModel):
    enabled: bool = True
    cosine: float = 0.97
    # Not 0.9 (the original spec value) — measured against a real
    # paraphrase (Jaccard ~0.47) vs. unrelated text (~0.18). At 0.9 this
    # would essentially never fire for real paraphrased duplicates.
    minhash_jaccard: float = 0.3
    severity: Severity = "warn"


class StaleVersionsCheckConfig(_StrictModel):
    enabled: bool = True
    severity: Severity = "warn"


class ChunkingDamageCheckConfig(_StrictModel):
    enabled: bool = True
    min_tokens: int = 40
    max_tokens: int = 800
    required_metadata: list[str] = Field(default_factory=list)
    severity: Severity = "warn"


FactType = Literal["number", "date", "money", "percent", "duration"]
_ALL_FACT_TYPES: list[FactType] = ["number", "date", "money", "percent", "duration"]


class ContradictionsCheckConfig(_StrictModel):
    # Unlike the other checks, this one can't run at all without a judge
    # (every candidate is judge-confirmed, never reported unconfirmed), so
    # it defaults off instead of forcing every scan to need one. Enabling
    # it without `judge:` set raises a clear config error, not a no-op.
    enabled: bool = False
    types: list[FactType] = Field(default_factory=lambda: list(_ALL_FACT_TYPES))
    severity: Severity = "error"


PiiType = Literal[
    "private_key", "aws_access_key", "github_token", "llm_api_key", "google_api_key", "slack_token",
    "stripe_key", "jwt", "url_password", "assigned_secret", "email", "iban", "credit_card", "us_ssn", "phone",
]


class PiiSecretsCheckConfig(_StrictModel):
    enabled: bool = True
    severity: Severity = "warn"  # personal data
    secret_severity: Severity = "error"  # credentials and keys
    ignore_types: list[PiiType] = Field(default_factory=list)
    # Regular expressions; a value matching one in full is not reported,
    # e.g. a public support address.
    allow: list[str] = Field(default_factory=list)

    @field_validator("allow")
    @classmethod
    def _allow_patterns_compile(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regular expression {pattern!r}: {exc}") from None
        return patterns


class PluginCheckConfig(BaseModel):
    """Settings for a third-party check. Unknown keys are kept, not
    rejected: only the check itself knows what it accepts."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    severity: Severity = "warn"


class ChecksConfig(_StrictModel):
    duplicates: DuplicatesCheckConfig = DuplicatesCheckConfig()
    stale_versions: StaleVersionsCheckConfig = StaleVersionsCheckConfig()
    chunking_damage: ChunkingDamageCheckConfig = ChunkingDamageCheckConfig()
    contradictions: ContradictionsCheckConfig = ContradictionsCheckConfig()
    pii_secrets: PiiSecretsCheckConfig = PiiSecretsCheckConfig()
    # Third-party checks to run, keyed by their registered name.
    plugins: dict[str, PluginCheckConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _plugins_are_not_builtins(self) -> "ChecksConfig":
        builtins = set(type(self).model_fields) - {"plugins"}
        clash = sorted(builtins & set(self.plugins))
        if clash:
            raise ValueError(f"configure built-in checks directly under `checks`, not under plugins: {clash}")
        return self


class HealthWeights(_StrictModel):
    # Defaults sum to 1.0, so 100% flagged on every dimension scores
    # exactly 0. Not required to sum to 1 if a user overrides them
    # (compute_health clamps to [0, 100] regardless).
    duplicates: float = 0.15
    stale_versions: float = 0.30
    chunking_damage: float = 0.20
    contradictions: float = 0.35


JudgeProvider = Literal["openai", "anthropic", "groq", "ollama"]


class JudgeConfig(_StrictModel):
    # Either `provider` (model optional, each has a default) or a full
    # litellm model string in `model`, e.g. "xai/grok-4.5".
    provider: JudgeProvider | None = None
    model: str | None = None
    api_key_env: str | None = None  # defaults to the provider's usual variable
    base_url: str | None = None  # proxy, gateway or self-hosted endpoint
    # Most new (uncached) judge calls one run may make; None = no limit.
    max_calls: int | None = Field(default=None, ge=0)
    concurrency: int = Field(default=4, ge=1)  # judge calls in flight at once
    calibration_set: Path | None = None
    min_agreement: float = 0.8

    @model_validator(mode="after")
    def _check_provider_or_model(self) -> "JudgeConfig":
        if self.provider is None and not self.model:
            raise ValueError("judge needs `provider` or `model`")
        return self


class EvalsConfig(_StrictModel):
    golden: Path
    k: list[int] = Field(default_factory=lambda: [1, 3, 5])
    metrics: list[str] = Field(default_factory=list)


class TargetConfig(_StrictModel):
    type: Literal["python", "http"]
    callable: str | None = None          # required when type == "python"
    url: str | None = None               # required when type == "http"
    method: str = "POST"
    answer_path: str = "$.answer"
    contexts_path: str = "$.contexts"
    # Only applies to type == "http" — a Python callable has no
    # cross-platform wall-clock timeout without extra threading complexity
    # (signal-based timeouts don't work on Windows); it needs its own.
    timeout: float = 30.0

    @model_validator(mode="after")
    def _check_fields_match_type(self) -> "TargetConfig":
        if self.type == "python" and not self.callable:
            raise ValueError('target.callable is required when target.type == "python"')
        if self.type == "http" and not self.url:
            raise ValueError('target.url is required when target.type == "http"')
        return self


class NewFindingsRule(_StrictModel):
    severity: Severity
    max: int = 0


class FailOnConfig(_StrictModel):
    health_drop: int | None = None
    new_findings: NewFindingsRule | None = None
    metric_drop: dict[str, float] = Field(default_factory=dict)


class KBGuardConfig(_StrictModel):
    store: StoreConfig
    metadata_map: dict[str, str] = Field(default_factory=dict)
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    checks: ChecksConfig = ChecksConfig()
    health: HealthWeights = HealthWeights()
    judge: JudgeConfig | None = None
    evals: EvalsConfig | None = None
    target: TargetConfig | None = None
    fail_on: FailOnConfig = FailOnConfig()

    @classmethod
    def from_yaml(cls, path: Path) -> "KBGuardConfig":
        raw = yaml.safe_load(path.read_text())
        return cls.model_validate(raw)


def resolve_env(var_name: str) -> str:
    """Resolve a secret given the *name* of an environment variable, e.g. the
    value of `store.settings.api_key_env`. Never pass the secret itself here.

    Called only at the point of use (inside an adapter's `connect()`, say) —
    never while loading config — so a missing secret only breaks the command
    that actually needed it, not every command that merely parses the file.
    """
    try:
        return os.environ[var_name]
    except KeyError:
        raise ConfigError(
            f"Environment variable {var_name!r} is not set (referenced by kbguard.yaml)"
        ) from None
