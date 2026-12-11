import hashlib
import json
import threading
from typing import Any

from kbguard.judge.cache import JudgeCache
from kbguard.judge.providers import ResolvedModel

# One real call plus one retry on parse failure — an explicit bounded
# loop, not a silent swallow, so a persistently malformed response raises.
_MAX_ATTEMPTS = 2


class JudgeError(Exception):
    """Raised when the configured judge provider's library isn't installed,
    the judge returns an empty response, or it returns non-JSON output on
    every attempt."""


class JudgeBudgetExceeded(JudgeError):
    """Raised instead of making a call that would go over judge.max_calls."""


class JudgeClient:
    """A provider-neutral LLM-as-judge client: same call shape whether the
    pinned model is OpenAI, Anthropic, or a local Ollama model, via
    litellm's model-string routing (e.g. "gpt-4o-mini", "ollama/llama3").

    `litellm` is imported lazily inside `_call`, not at module level, so
    a JudgeClient can be constructed (and even hit the cache) without
    litellm ever being imported.
    """

    def __init__(
        self,
        model: str,
        cache: JudgeCache,
        *,
        api_key_env: str | None = None,
        base_url: str | None = None,
        max_calls: int | None = None,
    ) -> None:
        self.max_calls = max_calls
        self.calls_made = 0
        self.skipped_calls = 0
        self._count_lock = threading.Lock()
        self.model = model
        self.llm = ResolvedModel(model=model, api_key_env=api_key_env, base_url=base_url)
        self._cache = cache

    def ask_json(self, prompt: str, schema_hint: str) -> dict[str, Any]:
        cached = self.cached(prompt, schema_hint)
        if cached is not None:
            return cached

        self._claim_call()
        parsed = self._ask_uncached(prompt, schema_hint)
        self._cache.set(_request_hash(self.llm, prompt, schema_hint), parsed)
        return parsed

    def cached(self, prompt: str, schema_hint: str) -> dict[str, Any] | None:
        return self._cache.get(_request_hash(self.llm, prompt, schema_hint))

    def _claim_call(self) -> None:
        with self._count_lock:
            if self.max_calls is not None and self.calls_made >= self.max_calls:
                self.skipped_calls += 1
                raise JudgeBudgetExceeded(f"judge.max_calls ({self.max_calls}) reached")
            self.calls_made += 1

    def ping(self) -> None:
        """One small real call, bypassing the cache — raises JudgeError if
        the provider, key or model doesn't work."""
        self._ask_uncached('Reply with {"ok": true}.', '{"ok": bool}')

    def _ask_uncached(self, prompt: str, schema_hint: str) -> dict[str, Any]:
        last_error: ValueError | None = None
        for _ in range(_MAX_ATTEMPTS):
            content = self._call(prompt, schema_hint)
            try:
                return _parse_json_object(content)
            except ValueError as exc:
                last_error = exc

        raise JudgeError(
            f"judge ({self.model}) returned non-JSON output {_MAX_ATTEMPTS} times in a row: {last_error}"
        )

    def _call(self, prompt: str, schema_hint: str) -> str:
        try:
            import litellm
            import openai
        except ImportError as exc:
            raise JudgeError(
                'the judge needs the \'litellm\' extra: pip install "kbguard[litellm]"'
            ) from exc

        try:
            response = litellm.completion(
                **self.llm.call_kwargs(),
                messages=[
                    {"role": "system", "content": f"Respond with JSON only, matching this shape: {schema_hint}"},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                # temperature=0 asks for the most likely token instead of
                # sampling — reduces but doesn't guarantee determinism
                # (see judge/calibrate.py).
                temperature=0.0,
            )
        except openai.OpenAIError as exc:
            # litellm maps every provider's exception (bad/missing key,
            # rate limit, timeout, ...) onto this one shared base, so a
            # bad API key surfaces as a clean message, not a raw traceback.
            raise JudgeError(f"judge ({self.model}) call failed: {exc}") from exc

        content = response.choices[0].message.content
        if not content:
            raise JudgeError(f"judge ({self.model}) returned an empty response")
        return content  # type: ignore[no-any-return]


class DryRunJudge:
    """Stands in for a JudgeClient to count the calls a run would make,
    without making any. Unanswered prompts get "no conflict", so every
    candidate is counted: the result is an upper bound."""

    def __init__(self, judge: JudgeClient) -> None:
        self._judge = judge
        self.model = judge.model
        self.total = 0
        self.new = 0

    def ask_json(self, prompt: str, schema_hint: str) -> dict[str, Any]:
        self.total += 1
        cached = self._judge.cached(prompt, schema_hint)
        if cached is not None:
            return cached
        self.new += 1
        return {"conflict": False}


def _parse_json_object(content: str) -> dict[str, Any]:
    """Not every provider honors JSON mode exactly: some wrap the object in
    a Markdown code fence or add a sentence around it."""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end < start:
            raise
        parsed = json.loads(content[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")  # noqa: TRY004 -- caught with JSONDecodeError
    return parsed


def _request_hash(llm: ResolvedModel, prompt: str, schema_hint: str) -> str:
    request = {"model": llm.model, "prompt": prompt, "schema_hint": schema_hint}
    if llm.base_url is not None:  # same model name, possibly a different server
        request["base_url"] = llm.base_url
    payload = json.dumps(request, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
