from typing import Any, Literal

from kbguard.checks.base import JudgeLike
from kbguard.judge.providers import ResolvedModel, resolved_model_of
from kbguard.models import EvalResult


def _cause(passed: bool) -> Literal["generation", "none"]:
    # By the time an answer-quality metric runs, retrieval is assumed to
    # have already succeeded — a retrieval-level cause is evaluate_retrieval's job.
    return "none" if passed else "generation"


def _build_litellm_deepeval_model(llm: ResolvedModel) -> Any:
    """Builds a real `DeepEvalBaseLLM` wrapping kbguard's pinned model via
    litellm. Must be a genuine subclass instance, not a composition
    wrapper — deepeval's metrics do `isinstance(model, DeepEvalBaseLLM)`,
    which a `__getattr__`-forwarding wrapper fails even if every method call
    would otherwise work.
    """
    from deepeval.models.base_model import DeepEvalBaseLLM

    model_name = llm.model

    class _Impl(DeepEvalBaseLLM):  # type: ignore[misc]  # deepeval.* is follow_imports="skip", so this resolves to Any
        def __init__(self) -> None:
            super().__init__(model=model_name)

        def load_model(self) -> "_Impl":
            return self

        def generate(self, prompt: str, *args: Any, **kwargs: Any) -> str:
            import litellm

            response = litellm.completion(**llm.call_kwargs(), messages=[{"role": "user", "content": prompt}])
            content: str = response.choices[0].message.content
            return content

        async def a_generate(self, prompt: str, *args: Any, **kwargs: Any) -> str:
            import litellm

            response = await litellm.acompletion(**llm.call_kwargs(), messages=[{"role": "user", "content": prompt}])
            content: str = response.choices[0].message.content
            return content

        def get_model_name(self, *args: Any, **kwargs: Any) -> str:
            return model_name

    return _Impl()


def _build_test_case(question: str, answer: str, contexts: list[str], reference: str | None) -> Any:
    from deepeval.test_case import LLMTestCase

    return LLMTestCase(input=question, actual_output=answer, retrieval_context=contexts, expected_output=reference)


def _score(name: str, metric: Any, test_case: Any) -> EvalResult:
    value = float(metric.measure(test_case))
    # deepeval's own threshold/success logic is used directly, unlike
    # ragas's MetricResult which carries no pass/fail judgment of its own.
    passed = bool(metric.is_successful())
    return EvalResult(question_id="", metric=name, value=value, passed=passed, cause=_cause(passed))


class DeepevalFaithfulness:
    name = "faithfulness"

    def __init__(self, metric: Any = None) -> None:
        self._metric = metric
        self._built_for_model: str | None = None

    def _get_metric(self, judge: JudgeLike) -> Any:
        if self._metric is not None:
            return self._metric
        if self._built_for_model != judge.model:
            from deepeval.metrics import FaithfulnessMetric

            self._metric = FaithfulnessMetric(model=_build_litellm_deepeval_model(resolved_model_of(judge)), async_mode=False)
            self._built_for_model = judge.model
        return self._metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        test_case = _build_test_case(question, answer, contexts, reference)
        return _score(self.name, self._get_metric(judge), test_case)


class DeepevalAnswerRelevancy:
    name = "answer_relevancy"

    def __init__(self, metric: Any = None) -> None:
        self._metric = metric
        self._built_for_model: str | None = None

    def _get_metric(self, judge: JudgeLike) -> Any:
        if self._metric is not None:
            return self._metric
        if self._built_for_model != judge.model:
            from deepeval.metrics import AnswerRelevancyMetric

            self._metric = AnswerRelevancyMetric(model=_build_litellm_deepeval_model(resolved_model_of(judge)), async_mode=False)
            self._built_for_model = judge.model
        return self._metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        test_case = _build_test_case(question, answer, contexts, reference)
        return _score(self.name, self._get_metric(judge), test_case)


class DeepevalContextualPrecision:
    name = "context_precision"

    def __init__(self, metric: Any = None) -> None:
        self._metric = metric
        self._built_for_model: str | None = None

    def _get_metric(self, judge: JudgeLike) -> Any:
        if self._metric is not None:
            return self._metric
        if self._built_for_model != judge.model:
            from deepeval.metrics import ContextualPrecisionMetric

            self._metric = ContextualPrecisionMetric(model=_build_litellm_deepeval_model(resolved_model_of(judge)), async_mode=False)
            self._built_for_model = judge.model
        return self._metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        # Unlike ragas's reference-free context precision, deepeval's
        # version needs expected_output as ground truth for ranking.
        if reference is None:
            raise ValueError("context_precision (deepeval) needs a golden row with reference_answer set")
        test_case = _build_test_case(question, answer, contexts, reference)
        return _score(self.name, self._get_metric(judge), test_case)


class DeepevalContextualRecall:
    name = "context_recall"

    def __init__(self, metric: Any = None) -> None:
        self._metric = metric
        self._built_for_model: str | None = None

    def _get_metric(self, judge: JudgeLike) -> Any:
        if self._metric is not None:
            return self._metric
        if self._built_for_model != judge.model:
            from deepeval.metrics import ContextualRecallMetric

            self._metric = ContextualRecallMetric(model=_build_litellm_deepeval_model(resolved_model_of(judge)), async_mode=False)
            self._built_for_model = judge.model
        return self._metric

    def score(
        self, question: str, answer: str, contexts: list[str], reference: str | None, judge: JudgeLike
    ) -> EvalResult:
        if reference is None:
            raise ValueError("context_recall (deepeval) needs a golden row with reference_answer set")
        test_case = _build_test_case(question, answer, contexts, reference)
        return _score(self.name, self._get_metric(judge), test_case)
