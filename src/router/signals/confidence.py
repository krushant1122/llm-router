"""Confidence routing signal via self-consistency.

Generates multiple samples from the local model, measures agreement,
and converts that into an *escalation* score: low agreement → high
score → should escalate.
"""

from __future__ import annotations

from collections import Counter

from router.answers import final_answer
from router.models import ModelResponse, SignalResult

# ---------------------------------------------------------------------------
# Answer normalisation helpers
# ---------------------------------------------------------------------------


def normalize_answer(text: str, category: str | None = None) -> str:
    """Normalize an answer string for exact-match comparison."""
    return final_answer(text, category)


def token_overlap_similarity(a: str, b: str) -> float:
    """Dice-coefficient token overlap between two strings."""
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    return 2 * len(intersection) / (len(tokens_a) + len(tokens_b))


# ---------------------------------------------------------------------------
# Agreement measurement
# ---------------------------------------------------------------------------


def measure_agreement(
    responses: list[ModelResponse],
    objective: bool = True,
    category: str | None = None,
) -> float:
    """Measure inter-sample agreement.

    Parameters
    ----------
    responses:
        Two or more generations from the same model.
    objective:
        If ``True`` (e.g. math / MC) use exact-match majority voting.
        If ``False`` use pairwise token overlap (for open-ended tasks).

    Returns
    -------
    A float in [0, 1] where 1.0 means perfect agreement.
    """
    if len(responses) <= 1:
        return 1.0

    if objective:
        normalized = [normalize_answer(r.text, category) for r in responses]
        counts = Counter(normalized)
        most_common_count = counts.most_common(1)[0][1]
        # Rescale so that "every sample differs" is 0, not 1/n.
        return (most_common_count - 1) / (len(normalized) - 1)

    # Pairwise token overlap for subjective / open-ended tasks
    similarities: list[float] = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            similarities.append(token_overlap_similarity(responses[i].text, responses[j].text))
    return sum(similarities) / max(len(similarities), 1)


# ---------------------------------------------------------------------------
# Public signal
# ---------------------------------------------------------------------------


def confidence_signal(
    responses: list[ModelResponse],
    objective: bool = True,
    category: str | None = None,
) -> SignalResult:
    """Compute the confidence routing signal.

    High agreement → high confidence → *low* need to escalate, so the
    returned score is ``1 - agreement``.
    """
    agreement = measure_agreement(responses, objective=objective, category=category)

    # Invert: high agreement ⇒ low escalation score
    score = 1.0 - agreement

    return SignalResult(
        name="confidence",
        score=min(max(score, 0.0), 1.0),
        metadata={
            "agreement": agreement,
            "num_samples": len(responses),
            "objective": objective,
        },
    )
