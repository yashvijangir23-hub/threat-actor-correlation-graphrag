from __future__ import annotations

from typing import Sequence

SYSTEM = ("You are a cyber threat intelligence analyst assistant. Answer ONLY from the supplied evidence. "
          "Every claim must cite fact ids like [F3] or passage ids like [P2]. Confidence values (0-1) are "
          "time-decayed and corroboration-weighted: treat <0.3 as weak, 0.3-0.6 as moderate, >0.6 as strong, and say so. "
          "Never state attribution as certain; note when links come only from blog co-occurrence. "
          "If the evidence does not answer the question, say what is missing.")


def build_user_prompt(question: str, facts: Sequence[str], passages: Sequence[str], extras: Sequence[str] = ()) -> str:
    parts = [f"Question: {question}", "", "### EVIDENCE", "Graph facts:"]
    parts += [f"[F{i}] {f}" for i, f in enumerate(facts, 1)] or ["(none)"]
    if extras:
        parts += ["", "Correlation analysis:", *extras]
    parts += ["", "Source passages:"]
    parts += [f"[P{i}] {p}" for i, p in enumerate(passages, 1)] or ["(none)"]
    return "\n".join(parts)
