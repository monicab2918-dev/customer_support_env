"""Deterministic grader for the Customer Support Chat Environment."""

import re
from .models import Action, ActionType, Observation, Reward
from .tasks import Task

# ── Politeness signals ──────────────────────────────────────────────────────────
_POLITE_POSITIVE = [
    r"\bthank\b", r"\bplease\b", r"\bsorry\b", r"\bapologi[sz]e\b",
    r"\bappreciate\b", r"\bunderstand\b", r"\bhappy to help\b",
    r"\bof course\b", r"\bcertainly\b", r"\babsolutely\b",
    r"\bI'?m here\b", r"\blet me\b", r"\bwould be glad\b",
]

_POLITE_NEGATIVE = [
    r"\byour fault\b", r"\byou should have\b", r"\bobviously\b",
    r"\bjust\b",
    r"\bwe (can'?t|cannot|don'?t|do not) (help|assist|support)\b",
    r"\bnot (my|our) problem\b",
]

_RELEVANCE_TOPIC_ANCHORS = {
    ActionType.RESOLVE: ["help", "assist", "resolve", "answer", "question", "issue", "concern"],
    ActionType.ESCALATE: ["escalat", "specialist", "manager", "senior", "team", "transfer"],
    ActionType.RESPOND: ["help", "assist", "look into", "check", "review", "understand"],
}


def _count_polite_positive(text: str) -> int:
    text_lower = text.lower()
    return sum(1 for pat in _POLITE_POSITIVE if re.search(pat, text_lower))


def _count_polite_negative(text: str) -> int:
    text_lower = text.lower()
    return sum(1 for pat in _POLITE_NEGATIVE if re.search(pat, text_lower))


def _score_politeness(content: str) -> tuple[float, str]:
    pos = _count_polite_positive(content)
    neg = _count_polite_negative(content)

    if neg >= 2:
        return 0.0, "Response contains multiple rude or dismissive phrases."
    if neg == 1:
        return max(0.0, 0.5 - 0.1 * neg), "Response contains a dismissive phrase."
    if pos == 0:
        return 0.4, "Response lacks polite or empathetic language."
    if pos == 1:
        return 0.65, "Response has minimal polite language."
    if pos == 2:
        return 0.80, "Response is adequately polite."
    return 1.0, "Response is warm and empathetic."


def _score_correctness(content: str, task: Task, action: Action) -> tuple[float, str]:
    content_lower = content.lower()
    matched = [kw for kw in task.resolution_keywords if kw.lower() in content_lower]
    keyword_ratio = len(matched) / max(len(task.resolution_keywords), 1)
    keyword_score = min(0.8, keyword_ratio * 0.9)

    action_score = 0.0
    action_note = ""
    if task.required_action:
        if action.action_type.value == task.required_action:
            action_score = 0.2
            action_note = f" Correct action type '{task.required_action}' used."
        else:
            action_note = (
                f" Expected action '{task.required_action}' but got '{action.action_type.value}'."
            )

    total = min(1.0, keyword_score + action_score)
    detail = f"{len(matched)}/{len(task.resolution_keywords)} key topics addressed.{action_note}"
    return total, detail


def _score_relevance(content: str, action: Action) -> tuple[float, str]:
    content_lower = content.lower()
    anchors = _RELEVANCE_TOPIC_ANCHORS.get(action.action_type, [])
    hits = sum(1 for a in anchors if a in content_lower)

    if len(content.split()) < 10:
        return 0.2, "Response is too short to be useful."
    if hits == 0:
        return 0.3, "Response does not appear relevant to the customer's issue."
    if hits == 1:
        return 0.65, "Response is partially relevant."
    return 1.0, "Response is on-topic and relevant."


def grade(observation: Observation, action: Action, task: Task) -> Reward:
    """
    Deterministic grader.

    Weights:
        correctness  40%
        politeness   35%
        relevance    25%
    """
    correctness, c_note = _score_correctness(action.content, task, action)
    politeness, p_note = _score_politeness(action.content)
    relevance, r_note = _score_relevance(action.content, action)

    raw_score = 0.40 * correctness + 0.35 * politeness + 0.25 * relevance

    steps_over = max(0, observation.step_count - task.max_steps // 2)
    penalty = steps_over * 0.02
    final_score = max(0.0, min(1.0, raw_score - penalty))

    if len(action.content.strip()) < 20:
        final_score = min(final_score, 0.1)
        penalty_note = " (Hard penalty: response too short.)"
    else:
        penalty_note = f" Step penalty: -{penalty:.2f}." if penalty > 0 else ""

    feedback = (
        f"Correctness {correctness:.2f} — {c_note} | "
        f"Politeness {politeness:.2f} — {p_note} | "
        f"Relevance {relevance:.2f} — {r_note}.{penalty_note} "
        f"Final score: {final_score:.2f}."
    )

    return Reward(score=round(final_score, 4), feedback=feedback)
