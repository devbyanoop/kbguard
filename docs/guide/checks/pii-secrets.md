# PII and secrets

Finds credentials and personal data stored in your chunks. Anything a retriever can reach, a user of your RAG system may be able to get back.

The check uses pattern matching only: no LLM, no network, no cost. It is on by default.

!!! warning "A clean result is not proof"
    Patterns are tuned to avoid false positives, so some values will be missed: names and postal addresses, unlabelled passwords, unformatted phone numbers, national ID numbers other than the US SSN, and key formats not listed below.

## What it finds

| Type | Category | Matches |
| --- | --- | --- |
| `private_key` | secret | PEM private key blocks |
| `aws_access_key` | secret | `AKIA…` / `ASIA…` access key ids |
| `github_token` | secret | `ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_` tokens |
| `llm_api_key` | secret | `sk-…` (OpenAI, Anthropic) and `gsk_…` (Groq) keys |
| `google_api_key` | secret | `AIza…` keys |
| `slack_token` | secret | `xox…` tokens |
| `stripe_key` | secret | live secret and restricted keys |
| `jwt` | secret | JSON Web Tokens |
| `url_password` | secret | passwords inside connection URLs |
| `assigned_secret` | secret | `password=…`, `api_key: …` and similar |
| `email` | pii | email addresses, except reserved domains such as `example.com` |
| `iban` | pii | IBANs with a valid checksum |
| `credit_card` | pii | card numbers with a valid checksum |
| `us_ssn` | pii | US Social Security numbers written `123-45-6789` |
| `phone` | pii | numbers with a `+` country code or written `(415) 555-0132` / `415-555-0132` |

Secrets are reported as `error`, personal data as `warn`. Each chunk gets at most one finding per type.

## Masking

Findings show a masked preview such as `AKIA***` or `j***@acme.io`, never the full value. While this check is enabled, the same masking is applied to text quoted by other findings and to report snippets.

The snapshot under `.kbguard/` still holds your chunk text in full. Treat it like the source data and keep it out of version control. The `contradictions` check and `golden generate` also send chunk text to your LLM provider unmasked.

## Configuration

```yaml
checks:
  pii_secrets:
    enabled: true
    severity: warn            # personal data
    secret_severity: error    # credentials and keys
    ignore_types: [phone]
    allow:                    # regular expressions matched against the whole value
      - "support@acme\\.io"
```

## Effect on scores and CI

These findings **don't change the health score**, which measures content quality. They do count in the report's summary and in `kbguard diff`: a `fail_on.new_findings` rule for `error` fails a build when a new secret appears.

When you first upgrade, a diff against an older baseline reports existing values as new findings. Fix them, or add them to `allow` or your ignore file, then take a new baseline.

## When you find a real secret

Revoke or rotate it first. Removing the chunk does not undo any exposure that already happened.
