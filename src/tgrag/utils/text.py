from __future__ import annotations

import re
import unicodedata

_STRIP_WORDS = re.compile(r"\b(group|team|gang|the)\b")


def normalize_alias(name: str) -> str:
    """Canonical comparison form: 'APT 41', 'APT-41', 'apt41' -> 'apt41'; 'Sandworm Team' -> 'sandworm'."""
    s = unicodedata.normalize("NFKC", name).casefold()
    s = re.sub(r"[\u2010-\u2015_]", "-", s)
    s = _STRIP_WORDS.sub(" ", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9.\-_]*", text.casefold())


def split_paragraphs(text: str) -> list[str]:
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return [p for p in parts if p]


def clip(text: str, n: int = 240) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"
