"""Regression tests for bugs that stopped the router from ever escalating."""

from __future__ import annotations

import pytest

from eval.scoring import score_arc, score_gsm8k
from router.baselines.systems import (
    ConfidenceOnlySystem,
    FrontierOnlySystem,
    ProposedSystem,
    RouterNoDecompositionSystem,
)
from router.clients.base import LocalClient
from router.clients.cache import ResponseCache
from router.models import ModelResponse, Task, TaskCategory
from router.signals.confidence import confidence_signal
from router.signals.verifier import check_arithmetic, verifier_signal


def _resp(*texts: str) -> list[ModelResponse]:
    return [ModelResponse(text=t, model_name="local") for t in texts]


class DisagreeingLocal(LocalClient):
    """A local model that gives a different answer every time it is asked."""

    model_name = "disagreeing"

    def __init__(self) -> None:
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def generate(self, prompt, temperature=0.0, max_tokens=2048, n=1):
        out = []
        for _ in range(n):
            self.calls += 1
            out.append(ModelResponse(text=f"Answer: {self.calls}", model_name=self.model_name))
        return out


@pytest.fixture
def math_task() -> Task:
    return Task(prompt="How many?", reference_answer="42", category=TaskCategory.GSM8K)


# --- signals can reach their full range -------------------------------------


def test_total_disagreement_scores_one():
    assert confidence_signal(_resp("10", "20", "30"), category="gsm8k").score == 1.0


def test_one_failed_check_is_a_failure():
    assert verifier_signal("5 + 5 = 11\nAnswer: 11", "gsm8k").score == 1.0


# --- escalation actually happens --------------------------------------------


def test_disagreement_escalates(config, mock_frontier, math_task, tmp_path):
    for i, cls in enumerate((ProposedSystem, RouterNoDecompositionSystem, ConfidenceOnlySystem)):
        frontier_calls = mock_frontier.requests_made
        system = cls(config, DisagreeingLocal(), mock_frontier, ResponseCache(tmp_path / str(i)))
        result = system.solve(math_task)
        assert result.routing_decision.escalate, cls.name
        assert mock_frontier.requests_made > frontier_calls, cls.name
        assert result.frontier_response is not None


def test_escalation_is_not_undone_by_decomposition(config, mock_frontier, math_task, tmp_path):
    """If every sub-task is answered locally, the prompt must still go to the frontier."""

    class SplittingLocal(DisagreeingLocal):
        def generate(self, prompt, temperature=0.0, max_tokens=2048, n=1):
            if "JSON response" in prompt:
                plan = '{"sub_tasks": [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]}'
                return [ModelResponse(text=plan, model_name=self.model_name)]
            return super().generate(prompt, temperature, max_tokens, n)

    system = ProposedSystem(config, SplittingLocal(), mock_frontier, ResponseCache(tmp_path))
    result = system.solve(math_task)
    assert result.routing_decision.escalate
    assert result.frontier_response is not None


def test_cached_samples_keep_disagreement(config, mock_frontier, math_task, tmp_path):
    """A second system reusing the cache must see all samples, not just the first."""
    cache = ResponseCache(tmp_path)
    local = DisagreeingLocal()
    first = ConfidenceOnlySystem(config, local, mock_frontier, cache).solve(math_task)
    calls = local.calls
    second = ConfidenceOnlySystem(config, local, mock_frontier, cache).solve(math_task)
    assert local.calls == calls
    assert second.routing_decision == first.routing_decision
    assert second.total_local_tokens == first.total_local_tokens


def test_escalation_reuses_frontier_only_answer(config, mock_frontier, math_task, tmp_path):
    cache = ResponseCache(tmp_path)
    FrontierOnlySystem(config, DisagreeingLocal(), mock_frontier, cache).solve(math_task)
    calls = mock_frontier.requests_made
    ConfidenceOnlySystem(config, DisagreeingLocal(), mock_frontier, cache).solve(math_task)
    assert mock_frontier.requests_made == calls


def test_failed_frontier_call_is_not_cached(tmp_path):
    from router.models import CacheKey

    cache = ResponseCache(tmp_path)
    key = CacheKey(model="m", prompt="p")
    cache.put(key, ModelResponse(text="ERROR: 429 quota", model_name="m"))
    cache.put(key, ModelResponse(text="", model_name="m", metadata={"error": "timeout"}))
    assert cache.get(key) is None


# --- answers are read correctly ---------------------------------------------


def test_math_answer_is_not_just_the_last_number():
    assert score_gsm8k("She needs $45.\nAnswer: 45 (to reach her goal of $150)", "45") == 1.0
    assert score_gsm8k("So \\boxed{1,250} out of 2,000", "1250") == 1.0
    assert score_gsm8k("The total is 42.", "42") == 1.0


def test_article_a_is_not_choice_a():
    assert score_arc("B) Water is a liquid", "B") == 1.0
    assert score_arc("The answer is C because it is a gas.", "C") == 1.0


def test_arc_labels_beyond_d():
    assert score_arc("E) Iron", "E") == 1.0
    assert score_arc("3) Iron", "3") == 1.0
    assert score_arc("2) Iron", "3") == 0.0


def test_number_in_option_text_does_not_hide_the_letter():
    assert (
        confidence_signal(_resp("A) 5 kg", "B) 5 kg", "C) 5 kg"), category="arc_challenge").score
        == 1.0
    )


@pytest.mark.parametrize(
    "text",
    [
        "5 + 3 + 2 = 10",
        "2.5 * 4 = 10",
        "10 / 4 = 2.5",
        "1,200 + 300 = 1,500",
        "$20 - $5 = $15",
        "10 / 3 = 3.33",
        "2 * 3 = 6 + 1 = 7",
        "- 5 + 5 = 10",
        "2^3 * 2 = 16",
    ],
)
def test_correct_arithmetic_is_not_flagged(text):
    assert check_arithmetic(text)[0]


@pytest.mark.parametrize(
    "text", ["12 - 5 = 6", "So 3 + 4 = 7. 5 + 5 = 11", "$20 - $5 = $14", "1,200 + 300 = 1,600"]
)
def test_wrong_arithmetic_is_flagged(text):
    assert not check_arithmetic(text)[0]


def test_thinking_tokens_are_reported_separately(config, monkeypatch):
    from types import SimpleNamespace as NS

    from router.clients.frontier import GeminiFrontierClient

    usage = NS(prompt_token_count=100, candidates_token_count=10, thoughts_token_count=200)
    reply = NS(text="42", usage_metadata=usage)
    client = GeminiFrontierClient(config, api_key="unused")
    fake = NS(models=NS(generate_content=lambda **kwargs: reply))
    monkeypatch.setattr(client, "_get_client", lambda: fake)
    response = client.generate("question")
    assert (response.output_tokens, response.thinking_tokens) == (10, 200)
    price = config.pricing.models[client.model_name]
    expected = (100 * price.input_per_1m + 210 * price.output_per_1m) / 1e6
    assert response.equivalent_cost_usd == pytest.approx(expected)


def test_numbered_reasoning_does_not_hide_the_letter():
    assert score_arc("1. Plants need light.\n2. So it is B", "B") == 1.0


def test_answer_line_containing_a_sum():
    assert score_gsm8k("The answer is 20 - 5 = 15", "15") == 1.0


@pytest.mark.parametrize(
    "text",
    ["The answer is A because it is hot.", "I think A is right", "A (the heart)", "A, the heart"],
)
def test_choice_a_in_a_sentence(text):
    assert score_arc(text, "A") == 1.0


@pytest.mark.parametrize("text", ["E) Iron", "3) Iron"])
def test_verifier_accepts_all_option_labels(text):
    assert verifier_signal(text, "arc_challenge").score == 0.0
