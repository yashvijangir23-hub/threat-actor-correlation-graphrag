"""Dictionary-based entity linker: surface forms in text -> entity keys.

Built from (resolved) entities, so it knows every alias. Rules that keep precision high:
  * aliases that are one short token (<5 chars), or a single short all-lowercase token, are ignored
    (ATT&CK has tools named 'net', 'at', 'ping', 'route');
  * aliases listed in `ambiguous` (common words) match only with exact casing;
  * a surface form that maps to several different entities is ambiguous and is not linked.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from tgrag.models import Entity, NodeType
from tgrag.utils.text import normalize_alias

LINKABLE = {NodeType.THREAT_ACTOR, NodeType.CAMPAIGN, NodeType.SOFTWARE}
_SUFFIX = re.compile(r"\s+(group|team|gang)$", re.IGNORECASE)


@dataclass(frozen=True)
class Mention:
    key: str
    surface: str
    start: int
    end: int


def _pattern(alias: str) -> str:
    runs = re.findall(r"[A-Za-z]+|[0-9]+", alias)          # 'APT28' also matches 'APT 28' / 'APT-28'
    return r"[\s\-_]*".join(re.escape(r) for r in runs)


class Gazetteer:
    def __init__(self, entities: Iterable[Entity], ambiguous: Optional[set[str]] = None,
                 types: Optional[set[NodeType]] = None):
        ambiguous = ambiguous or set()
        types = types or LINKABLE
        index: dict[str, set[str]] = {}
        exact_case: dict[str, str] = {}
        forms: list[str] = []
        exact_forms: list[str] = []
        for ent in entities:
            if ent.type not in types:
                continue
            for alias in ent.all_names():
                for variant in {alias, _SUFFIX.sub("", alias)}:
                    norm = normalize_alias(variant)
                    tokens = re.findall(r"[A-Za-z0-9]+", variant)
                    if len(norm) < 4 or (len(tokens) == 1 and len(norm) < 5):
                        continue
                    if len(tokens) == 1 and variant.islower() and len(norm) < 8:
                        continue                      # lowercase utilities such as 'route', 'netsh' read as plain words
                    index.setdefault(norm, set()).add(ent.key)
                    if variant in ambiguous:
                        exact_case[norm] = variant
                        exact_forms.append(variant)
                    else:
                        forms.append(variant)
        self._index = {n: sorted(k) for n, k in index.items()}
        self._exact_case = exact_case
        self._ci = self._compile(forms, re.IGNORECASE)
        self._cs = self._compile(exact_forms, 0)

    @staticmethod
    def _compile(forms: list[str], flags: int):
        if not forms:
            return None
        pats = sorted({_pattern(f) for f in forms}, key=len, reverse=True)
        return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(pats) + r")(?![A-Za-z0-9])", flags)

    def resolve_name(self, name: str) -> list[str]:
        return self._index.get(normalize_alias(name), [])

    def find(self, text: str) -> list[Mention]:
        out: list[Mention] = []
        for rx in (self._ci, self._cs):
            if rx is None:
                continue
            for m in rx.finditer(text):
                norm = normalize_alias(m.group(0))
                keys = self._index.get(norm, [])
                if len(keys) != 1:
                    continue                      # unknown or ambiguous surface form
                if norm in self._exact_case and re.sub(r"\s+", " ", m.group(0)) != self._exact_case[norm]:
                    continue
                out.append(Mention(keys[0], m.group(0), m.start(), m.end()))
        return sorted(out, key=lambda x: x.start)
