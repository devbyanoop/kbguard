"""The pii_secrets check. Fake credentials are assembled at run time so that
secret scanners don't flag this file."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from kbguard.checks.base import CheckContext
from kbguard.checks.pii_secrets import PiiSecretsCheck, find_matches, redact_text, redact_value
from kbguard.config import PiiSecretsCheckConfig
from kbguard.ingest.snapshot import SnapshotReader, SnapshotWriter
from kbguard.models import Chunk, Finding
from kbguard.report.enrich import enrich_findings, suggested_action

_AWS = "AKIA" + "ABCDEFGH12345678"
_GITHUB = "ghp_" + "a1B2" * 9
_LLM = "sk-proj-" + "a1B2" * 10
_GROQ = "gsk_" + "a1B2" * 12
_GOOGLE = "AIza" + "a" * 34 + "1"
_SLACK = "xoxb-" + "1234567890-abcdef"
_STRIPE = "sk_live_" + "a1B2" * 6
_JWT = ".".join(["eyJ" + "hbGciOiJIUzI1", "eyJ" + "zdWIiOiIxMjM0", "c2lnbmF0dXJl"])
_KEY_BLOCK = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEsecretbody\n-----END RSA " + "PRIVATE KEY-----"


def _types(text: str, allow: tuple[str, ...] = ()) -> list[str]:
    return [m.type for m in find_matches(text, allow)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"key {_AWS}.", "aws_access_key"),
        (f"token {_GITHUB}", "github_token"),
        (f"use {_LLM} here", "llm_api_key"),
        (f"use {_GROQ} here", "llm_api_key"),
        (f"maps {_GOOGLE}", "google_api_key"),
        (f"slack {_SLACK}", "slack_token"),
        (f"stripe {_STRIPE}", "stripe_key"),
        (f"Bearer {_JWT}", "jwt"),
        (_KEY_BLOCK, "private_key"),
        ("postgres://app:hunter22@db.internal.acme.io/prod", "url_password"),
        ("DB_PASSWORD=Sup3rS3cretValue", "assigned_secret"),
        ('{"api_key": "9f8a7b6c5d4e3f2a"}', "assigned_secret"),
        ("write to jane.doe@acme.io.", "email"),
        ("IBAN GB82 WEST 1234 5698 7654 32 THEN reply", "iban"),
        ("card 4111 1111 1111 1111.", "credit_card"),
        ("SSN 123-45-6789", "us_ssn"),
        ("call +44 20 7946 0958 today", "phone"),
        ("call (415) 555-0132", "phone"),
    ],
)
def test_detects(text: str, expected: str) -> None:
    assert _types(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "Refunds are issued within 30 days of purchase.",
        "Order 1234567890123456 shipped on 2026-01-15 at version 10.2.3.4.",
        "card 4111 1111 1111 1112",  # fails the checksum
        "password: required",
        "token = response.token",
        "password: <your-password>",
        "api_key=${API_KEY}",
        "mail user@example.com or admin@host.test",
        "postgres://user:****@localhost/db",
        "SKU 000-12-3456",
        "see https://acme.io/docs/sk-overview",
    ],
)
def test_ignores(text: str) -> None:
    assert _types(text) == []


def test_allow_patterns_must_match_the_whole_value() -> None:
    text = "support@acme.io and support@acme.io.au"
    assert [m.value for m in find_matches(text, [r"support@acme\.io"])] == ["support@acme.io.au"]


def test_redact_masks_every_value_and_keeps_the_rest() -> None:
    text = f"Key {_AWS}, mail jane@acme.io, card 4111111111111111.\n{_KEY_BLOCK}\ndone"
    redacted = redact_text(text)

    for secret in (_AWS, "jane@", "4111111111111111", "MIIEsecretbody"):
        assert secret not in redacted
    assert "AKIA***" in redacted and "j***@acme.io" in redacted and redacted.endswith("done")
    assert redact_value({"line": [text], "n": 1}) == {"line": [redacted], "n": 1}


def test_an_unterminated_private_key_is_masked_to_the_end() -> None:
    assert "body" not in redact_text("-----BEGIN " + "PRIVATE KEY-----\nbody body")


def _run(tmp_path: Path, text: str, **config: Any) -> list[Finding]:
    writer = SnapshotWriter(tmp_path / "snap", collection="c", adapter_name="chroma", embedding_model="fake")
    writer.write_chunk(Chunk(id="a", text=text, embedding=[1.0, 0.0], metadata={}))
    writer.close()
    ctx = CheckContext(config=PiiSecretsCheckConfig(**config))
    return list(PiiSecretsCheck().run(SnapshotReader(tmp_path / "snap"), ctx))


def test_one_finding_per_type_with_masked_evidence(tmp_path: Path) -> None:
    findings = _run(tmp_path, f"{_AWS} a@acme.io b@acme.io")

    assert [(f.evidence["type"], f.severity, f.evidence["count"]) for f in findings] == [
        ("aws_access_key", "error", 1),
        ("email", "warn", 2),
    ]
    assert len({f.fingerprint for f in findings}) == 2
    assert not any(_AWS in f"{f.message}{f.evidence}" for f in findings)
    assert "Revoke" in suggested_action(findings[0])


def test_ignore_types_and_disabled(tmp_path: Path) -> None:
    assert _run(tmp_path / "1", "a@acme.io", ignore_types=["email"]) == []
    assert _run(tmp_path / "2", "a@acme.io", enabled=False) == []


def test_report_snippets_are_redacted_before_truncation(tmp_path: Path) -> None:
    text = "x" * 135 + f" {_GITHUB}"
    findings = _run(tmp_path, text)
    chunk = Chunk(id="a", text=text, embedding=[1.0, 0.0], metadata={})

    [item] = enrich_findings(findings, {"a": chunk})

    assert "ghp_a1B2" not in item["chunks"][0]["snippet"]


def test_bad_config_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PiiSecretsCheckConfig(allow=["("])
    with pytest.raises(ValidationError):
        PiiSecretsCheckConfig(ignore_types=["emails"])
