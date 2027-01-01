"""Read the final answer out of a model's reply.

Shared by the scorer, the confidence signal and the verifier, so that all three
agree on what a reply actually answered.
"""

from __future__ import annotations

import re

_NUMBER = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"
_MARKED = [
    r"(?:final\s+)?answer\s*(?:is)?\s*[:=]?\s*[^\w\n-]*?({num})(?:[^\n=]*=\s*[^\w\n-]*?({num}))*",
    r"####\s*[^\w\n-]*?({num})",
    r"\\boxed\{{[^\d\n}}-]*({num})",
]
_MARKED_NUMBER = [re.compile(p.format(num=_NUMBER), re.IGNORECASE) for p in _MARKED]
_CHOICE = [
    re.compile(r"(?i:answer|choice|option)\s*(?:is)?\s*[:\s]*[*(\[]*([A-E])\b"),
    re.compile(r"(?i:answer|choice|option)\s*(?:is)?\s*[:\s]*[*(\[]*([a-e])\W*$", re.MULTILINE),
    re.compile(r"^\W*([A-Ea-e])(?:[).:\]*]|\s*$)", re.MULTILINE),
    re.compile(r"\*\*([A-E])\*\*"),
    re.compile(r"\b([A-E])\)"),
    re.compile(r"\b([B-E])\b"),
    re.compile(r"((?<=[a-z] )A\b|\bA\b(?!\s+[a-z]))"),
    re.compile(r"(?i:answer|choice|option)\s*(?:is)?\s*[:\s]*[*(\[]*([1-5])\b"),
    re.compile(r"^\W*([1-5])(?:[).:\]*]|\s*$)", re.MULTILINE),
]


def _clean(number: str) -> str:
    return number.replace(",", "").rstrip(".")


def extract_number(text: str) -> str | None:
    """Return the marked final number ("Answer: 5", "#### 5", "\\boxed{5}"), else the last one."""
    for pattern in _MARKED_NUMBER:
        found = pattern.findall(text)
        if found:
            last = found[-1]
            # "The answer is 20 - 5 = 15": the result follows the last "=".
            return _clean(last if isinstance(last, str) else last[1] or last[0])
    found = re.findall(_NUMBER, text)
    return _clean(found[-1]) if found else None


def extract_letter(text: str) -> str | None:
    """Return the chosen option label (A-E, or 1-5 as some ARC questions use)."""
    for pattern in _CHOICE:
        found = pattern.findall(text)
        if found:
            return found[-1].upper()
    return None


def final_answer(text: str, category: str | None = None) -> str:
    """Normalise a reply for exact comparison with other replies."""
    answer: str | None = None
    if category == "gsm8k":
        answer = extract_number(text)
    elif category == "arc_challenge":
        answer = extract_letter(text)
    elif category is None:
        marked = re.findall(r"answer\s*:\s*(.+)", text, re.IGNORECASE)
        answer = marked[-1].strip(" .*") if marked else extract_number(text) or extract_letter(text)
    if category == "gsm8k" and answer is not None:
        try:
            answer = f"{float(answer):g}"
        except ValueError:
            pass
    return (answer if answer is not None else text).strip().lower()
