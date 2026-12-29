"""Finds credentials and personal data stored in chunk text.

Pattern matching only: no model, no network. It favours precision over
recall, so a clean result is not proof that a collection holds no secrets
or personal data.

Matched values are never written out in full. Findings carry masked
previews, and `redact_text` masks the same values wherever chunk text is
echoed (other checks' evidence, report snippets).
"""

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import cast

from kbguard.checks.base import CheckContext
from kbguard.config import PiiSecretsCheckConfig
from kbguard.ingest.snapshot import SnapshotReader
from kbguard.models import Finding, Severity, compute_fingerprint

_MAX_PREVIEWS = 3

# Values that show the shape of a secret without being one.
_PLACEHOLDER_RE = re.compile(r"(?i)^[<${%*\[]|x{4,}|\*{3,}|\.{3}|example|changeme|your[_-]|redacted|placeholder|dummy")

# Domains reserved for documentation and testing (RFC 2606 / 6761).
_RESERVED_DOMAIN_RE = re.compile(r"(?i)(^|\.)(example\.(com|org|net)|example|test|invalid|localhost)$")


@dataclass(frozen=True)
class _Detector:
    name: str
    is_secret: bool
    pattern: re.Pattern[str]
    # Returns the part of the match that really is a value, or None to skip it.
    accept: Callable[[str], str | None] = lambda value: value


@dataclass(frozen=True)
class Match:
    type: str
    is_secret: bool
    start: int
    end: int
    value: str


def _not_placeholder(value: str) -> str | None:
    return None if _PLACEHOLDER_RE.search(value) else value


def _assigned_secret(value: str) -> str | None:
    value = value.rstrip(".)]}")
    if len(value) < 8 or _PLACEHOLDER_RE.search(value):
        return None
    # "password: required" or "token = response.token" are not secrets.
    return value if re.search(r"[0-9!@#$%^&*]", value) else None


def _email(value: str) -> str | None:
    domain = value.rsplit("@", 1)[1]
    return None if _RESERVED_DOMAIN_RE.search(domain) else value


def _phone(value: str) -> str | None:
    return value if 8 <= sum(c.isdigit() for c in value) <= 15 else None


def _credit_card(value: str) -> str | None:
    digits = [int(c) for c in value if c.isdigit()]
    if not 13 <= len(digits) <= 19 or digits[0] not in (2, 3, 4, 5, 6) or len(set(digits)) == 1:
        return None
    # Luhn checksum.
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2) for i, d in enumerate(reversed(digits)))
    return value if total % 10 == 0 else None


def _iban(value: str) -> str | None:
    # The pattern can swallow a following upper-case word, so drop trailing
    # groups until the checksum holds.
    while True:
        compact = value.replace(" ", "")
        if len(compact) < 15:
            return None
        rearranged = compact[4:] + compact[:4]
        if len(compact) <= 34 and int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1:
            return value
        if " " not in value:
            return None
        value = value.rsplit(" ", 1)[0]


# Order matters: where two detectors match overlapping text, the earlier wins.
_DETECTORS: tuple[_Detector, ...] = (
    _Detector(
        "private_key", True,
        re.compile(
            r"-----BEGIN [A-Z ]{0,20}PRIVATE KEY(?: BLOCK)?-----"
            r"(?:.*?-----END [A-Z ]{0,20}PRIVATE KEY(?: BLOCK)?-----|.*)",
            re.DOTALL,
        ),
    ),
    _Detector("aws_access_key", True, re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])"), _not_placeholder),
    _Detector(
        "github_token", True,
        re.compile(r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{40,255})"),
        _not_placeholder,
    ),
    _Detector("llm_api_key", True, re.compile(r"(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{32,}|gsk_[A-Za-z0-9]{40,})"), _not_placeholder),
    _Detector("google_api_key", True, re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])"), _not_placeholder),
    _Detector("slack_token", True, re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}"), _not_placeholder),
    _Detector("stripe_key", True, re.compile(r"(?<![A-Za-z0-9_])[sr]k_live_[A-Za-z0-9]{16,}"), _not_placeholder),
    _Detector("jwt", True, re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    _Detector(
        "url_password", True,
        re.compile(r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]{1,30}://[^\s/:@]{0,100}:(?P<value>[^\s/@]{3,200})@"),
        _not_placeholder,
    ),
    _Detector(
        "assigned_secret", True,
        re.compile(
            r"(?i)(?<![A-Za-z])(?:password|passwd|pwd|secret|client_secret|api[_-]?key|access[_-]?key|"
            r"access[_-]?token|auth[_-]?token|token)[\"']?\s{0,5}[:=]\s{0,5}[\"']?(?P<value>[^\s\"',;]{8,200})"
        ),
        _assigned_secret,
    ),
    _Detector(
        "email", False,
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,8}\.[A-Za-z]{2,24}"),
        _email,
    ),
    _Detector("iban", False, re.compile(r"(?<![A-Z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Z0-9])"), _iban),
    _Detector("credit_card", False, re.compile(r"(?<![\w.-])\d(?:[ -]?\d){12,18}(?![\w-]|\.\d)"), _credit_card),
    _Detector("us_ssn", False, re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])")),
    # Only clearly formatted numbers: a bare run of digits is far more often
    # an order or account number than a phone number.
    _Detector(
        "phone", False,
        re.compile(
            r"(?<![\w+.-])(?:\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{2,5}(?:[ .-]?\d{2,5}){1,3}"
            r"|\(\d{3}\)[ .-]?\d{3}[ .-]\d{4}|\d{3}-\d{3}-\d{4})(?![\w-]|\.\d)"
        ),
        _phone,
    ),
)


def find_matches(text: str, allow: Sequence[str] = ()) -> list[Match]:
    """Every secret or personal value in `text`, in order of appearance and
    without overlaps. A value fully matching an `allow` pattern is skipped."""
    allowed = [re.compile(pattern, re.IGNORECASE) for pattern in allow]
    found: list[Match] = []
    for detector in _DETECTORS:
        group = "value" if "value" in detector.pattern.groupindex else 0
        for match in detector.pattern.finditer(text):
            value = detector.accept(match.group(group))
            if value is None or any(pattern.fullmatch(value) for pattern in allowed):
                continue
            start = match.start(group)
            end = start + len(value)
            if any(start < other.end and other.start < end for other in found):
                continue
            found.append(Match(detector.name, detector.is_secret, start, end, value))
    return sorted(found, key=lambda m: m.start)


def mask(match: Match) -> str:
    """A preview that lets someone locate the value without revealing it."""
    value = match.value
    if match.type == "private_key":
        return "[private key]"
    if match.type == "email":
        local, domain = value.rsplit("@", 1)
        return f"{local[0]}***@{domain}"
    if match.type in ("url_password", "assigned_secret"):
        return "***"
    if match.is_secret:
        return f"{value[:4]}***"
    return f"***{value[-2:]}"


def redact_text(text: str, allow: Sequence[str] = ()) -> str:
    parts: list[str] = []
    position = 0
    for match in find_matches(text, allow):
        parts += [text[position : match.start], mask(match)]
        position = match.end
    return "".join([*parts, text[position:]])


def redact_value(value: object, allow: Sequence[str] = ()) -> object:
    """`redact_text` applied to every string inside a finding's evidence."""
    if isinstance(value, str):
        return redact_text(value, allow)
    if isinstance(value, dict):
        return {key: redact_value(item, allow) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [redact_value(item, allow) for item in value]
    return value


class PiiSecretsCheck:
    name = "pii_secrets"
    default_severity: Severity = "warn"

    def run(self, snapshot: SnapshotReader, ctx: CheckContext) -> Iterator[Finding]:
        config = cast(PiiSecretsCheckConfig, ctx.config)
        if not config.enabled:
            return

        for chunk in snapshot.chunks():
            by_type: dict[str, list[Match]] = {}
            for match in find_matches(chunk.text, config.allow):
                if match.type not in config.ignore_types:
                    by_type.setdefault(match.type, []).append(match)

            for kind, matches in by_type.items():
                is_secret = matches[0].is_secret
                previews = list(dict.fromkeys(mask(m) for m in matches))[:_MAX_PREVIEWS]
                label = kind.replace("_", " ")
                yield Finding(
                    check=self.name,
                    severity=config.secret_severity if is_secret else config.severity,
                    chunk_ids=[chunk.id],
                    message=f"Chunk {chunk.id!r} contains {len(matches)} {label} value(s): {', '.join(previews)}",
                    evidence={
                        "category": "secret" if is_secret else "pii",
                        "type": kind,
                        "count": len(matches),
                        "masked": previews,
                    },
                    fingerprint=compute_fingerprint(self.name, [chunk.id], identity_keys=[kind]),
                )
