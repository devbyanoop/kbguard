from collections.abc import Callable
from typing import Any, Literal

from kbguard.checks.base import JudgeLike
from kbguard.judge.providers import ResolvedModel, resolved_model_of
from kbguard.models import EvalResult

# Not independently measured against real faithful/unfaithful pairs — no
# labeled corpus was available. A reasonable midpoint, not a calibrated
# value; revisit once judge/calibrate.py has real agreement data.
_DEFAULT_PASS_THRESHOLD = 0.5


def _build_ragas_llm(llm: ResolvedModel) -> Any:
    """Wires kbguard's pinned model string into ragas's LLM abstraction.

    This file owns adapting ragas's call shape to kbguard's, not
    re-verifying ragas's own scoring — the classes below are unit-tested
    against an injectable ragas metric object (`ragas_metric` param)
    instead of mocking litellm, since instructor's structured-output
    parsing can't be exercised without a real provider call.
    """
    import instructor
    import litellm
    from ragas.llms import llm_factory

    client = instructor.from_litellm(litellm.acompletion)
    # Extra kwargs are forwarded to every litellm call ragas makes.
    return llm_factory(provider="litellm", client=client, adapter="litellm", **llm.call_kwargs())


def _cause(passed: bool) -> Literal["generation", "none"]:
    # By the time an answer-quality metric runs, retrieval is assumed to
    # have already succeeded — a retrieval-level cause is evaluate_retrieval's job.
    return "none" if passed else "generation"


def _result(name: str, value: float) -> EvalResult:
    # question_id left blank — score() only gets raw strings, not the
    # GoldenRow; the caller sets it per row (dataclasses.replace(...)).
    passed = value >= _DEFAULT_PASS_THRESHOLD
    return EvalResult(question_id="", metric=name, value=value, passed=passed, cause=_cause(passed))


class RagasFaithfulness:
    name = "faithfulness"

    def __init__(self, ragas_metric: Any = None) -> None:
        self._ragas_metric = ragas_metric
        self._built_for_model: str | None = None

    def _metric(self, judge: JudgeLike) -> Any:
        if self._ragas_metric is not None:
            return self._ragas_metric
        if self._built_for_model != judge.model:
            from ragas.metrics.collections import Faithfulness

            self._ragas_metric = Faithfulness(llm=_build_ragas_llm(resolved_model_of(judge)))
            self._built_for_model = judge.model
        return self._ragas_metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        result = self._metric(judge).score(user_input=question, response=answer, retrieved_contexts=contexts)
        return _result(self.name, float(result))


class _CallableRagasEmbedding:
    """Wraps kbguard's own embedder callable into ragas's
    BaseRagasEmbedding interface. Built instead of using ragas's
    `embedding_factory()` default, which constructs an OpenAI embeddings
    client unconditionally with no way to route through the user's
    actually-configured model.
    """

    def __init__(self, embed: Callable[[str], list[float]]) -> None:
        from ragas.embeddings import BaseRagasEmbedding

        # Dynamically-created subclass so this module never imports
        # ragas.embeddings at module scope — keeps the extra optional.
        class _Impl(BaseRagasEmbedding):
            def embed_text(self, text: str, **kwargs: Any) -> list[float]:
                return embed(text)

            async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
                return embed(text)

        self._impl = _Impl()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._impl, name)


class RagasAnswerRelevancy:
    name = "answer_relevancy"

    def __init__(self, embedder: Callable[[str], list[float]], ragas_metric: Any = None) -> None:
        self._embedder = embedder
        self._ragas_metric = ragas_metric
        self._built_for_model: str | None = None

    def _metric(self, judge: JudgeLike) -> Any:
        if self._ragas_metric is not None:
            return self._ragas_metric
        if self._built_for_model != judge.model:
            from ragas.metrics.collections import AnswerRelevancy

            llm = _build_ragas_llm(resolved_model_of(judge))
            embeddings = _CallableRagasEmbedding(self._embedder)
            self._ragas_metric = AnswerRelevancy(llm=llm, embeddings=embeddings)  # type: ignore[arg-type]
            self._built_for_model = judge.model
        return self._ragas_metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        result = self._metric(judge).score(user_input=question, response=answer)
        return _result(self.name, float(result))


class RagasContextPrecision:
    name = "context_precision"

    def __init__(self, ragas_metric: Any = None) -> None:
        self._ragas_metric = ragas_metric
        self._built_for_model: str | None = None

    def _metric(self, judge: JudgeLike) -> Any:
        if self._ragas_metric is not None:
            return self._ragas_metric
        if self._built_for_model != judge.model:
            from ragas.metrics.collections import ContextPrecisionWithoutReference

            self._ragas_metric = ContextPrecisionWithoutReference(llm=_build_ragas_llm(resolved_model_of(judge)))
            self._built_for_model = judge.model
        return self._ragas_metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        result = self._metric(judge).score(user_input=question, response=answer, retrieved_contexts=contexts)
        return _result(self.name, float(result))


class RagasContextRecall:
    name = "context_recall"

    def __init__(self, ragas_metric: Any = None) -> None:
        self._ragas_metric = ragas_metric
        self._built_for_model: str | None = None

    def _metric(self, judge: JudgeLike) -> Any:
        if self._ragas_metric is not None:
            return self._ragas_metric
        if self._built_for_model != judge.model:
            from ragas.metrics.collections import ContextRecall

            self._ragas_metric = ContextRecall(llm=_build_ragas_llm(resolved_model_of(judge)))
            self._built_for_model = judge.model
        return self._ragas_metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        # context_recall genuinely needs a reference to mean anything —
        # unlike the other metrics here, there's no meaningful degraded
        # behavior without one.
        if reference is None:
            raise ValueError("context_recall needs a golden row with reference_answer set; this one has none")
        result = self._metric(judge).score(user_input=question, retrieved_contexts=contexts, reference=reference)
        return _result(self.name, float(result))
