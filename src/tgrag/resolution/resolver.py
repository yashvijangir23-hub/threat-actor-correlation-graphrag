"""Entity resolution: collapse aliases of the same real-world actor/campaign/tool into one canonical node.

Strategy (ordered, each step guarded so that two *authoritative* (ATT&CK-ID'd) entities are never
merged by accident):
  A. curated hints            - analyst-approved merge groups (may merge authoritative entities)
  B. exact normalised alias   - 'APT 41' == 'apt41'; weak entities merge into the single authoritative
                                owner of an alias; shared aliases between authoritative entities are
                                reported as overlaps instead of merged
  C. fuzzy match (weak only)  - difflib ratio >= threshold against authoritative aliases of the same type
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Iterable, Optional

from tgrag.models import Entity, NodeType
from tgrag.utils.text import normalize_alias

RESOLVABLE = {NodeType.THREAT_ACTOR, NodeType.CAMPAIGN, NodeType.SOFTWARE}


@dataclass(frozen=True)
class MergeHint:
    type: NodeType
    names: tuple[str, ...]
    canonical: Optional[str] = None
    note: str = ""


@dataclass
class MergeRecord:
    members: list[str]
    reason: str          # hint | alias | fuzzy
    detail: str = ""
    score: float = 1.0


@dataclass
class Resolution:
    canonical: dict[str, Entity]                       # canonical key -> merged entity
    mapping: dict[str, str]                            # any original key -> canonical key
    merges: list[MergeRecord] = field(default_factory=list)
    overlaps: list[tuple[str, str, str]] = field(default_factory=list)   # (canonical a, canonical b, shared alias)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)        # alias -> candidate canonical keys

    def remap(self, key: str) -> str:
        return self.mapping.get(key, key)


class _UnionFind:
    def __init__(self, auth: dict[str, bool]):
        self.parent = {k: k for k in auth}
        self.auth_count = {k: int(v) for k, v in auth.items()}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def can_union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        return ra == rb or not (self.auth_count[ra] and self.auth_count[rb])

    def union(self, a: str, b: str, force: bool = False) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if not force and not self.can_union(a, b):
            return False
        keep, drop = (ra, rb) if ra < rb else (rb, ra)
        self.parent[drop] = keep
        self.auth_count[keep] += self.auth_count[drop]
        return True


class EntityResolver:
    def __init__(self, hints: Iterable[MergeHint] = (), fuzzy_threshold: float = 0.93, min_fuzzy_len: int = 6):
        self._hints = list(hints)
        self._fuzzy, self._min_len = fuzzy_threshold, min_fuzzy_len
        self._preferred: set[str] = set()

    def resolve(self, entities: Iterable[Entity]) -> Resolution:
        ents: dict[str, Entity] = {}
        for e in entities:                                   # tolerate duplicates across batches
            ents[e.key] = self._combine(ents[e.key], e, e.key) if e.key in ents else e
        uf = _UnionFind({k: e.authoritative for k, e in ents.items()})
        self._preferred = set()
        merges: list[MergeRecord] = []
        pending_overlaps: list[tuple[str, str, str]] = []
        ambiguous_raw: dict[str, set[str]] = {}

        for t in RESOLVABLE:
            group = [e for e in ents.values() if e.type is t]
            alias_index: dict[str, list[str]] = defaultdict(list)
            for e in group:
                for n in {normalize_alias(a) for a in e.all_names() if normalize_alias(a)}:
                    alias_index[n].append(e.key)
            self._apply_hints(t, group, alias_index, uf, merges)
            self._apply_aliases(alias_index, ents, uf, merges, pending_overlaps, ambiguous_raw)
            self._apply_fuzzy(group, ents, uf, merges)

        return self._materialize(ents, uf, merges, pending_overlaps, ambiguous_raw)

    # -- steps --------------------------------------------------------------------------------
    def _apply_hints(self, t, group, alias_index, uf, merges):
        group_by_key = {e.key: e for e in group}
        for h in (x for x in self._hints if x.type is t):
            keys = []
            for name in h.names:
                keys += alias_index.get(normalize_alias(name), [])
            keys = list(dict.fromkeys(keys))
            if h.canonical:                                  # analyst-chosen display entity wins
                want = normalize_alias(h.canonical)
                self._preferred.update(k for k in keys if any(
                    normalize_alias(n) == want for n in (group_by_key[k].name,)))
            for other in keys[1:]:
                if uf.union(keys[0], other, force=True):
                    merges.append(MergeRecord([keys[0], other], "hint", h.note or "curated merge group"))

    def _apply_aliases(self, alias_index, ents, uf, merges, overlaps, ambiguous):
        for alias, keys in alias_index.items():
            if len(keys) < 2:
                continue
            auth_roots = sorted({uf.find(k) for k in keys if ents[k].authoritative})
            weak = [k for k in keys if not ents[k].authoritative]
            if len(auth_roots) == 1:
                for w in weak:
                    if uf.union(auth_roots[0], w):
                        merges.append(MergeRecord([auth_roots[0], w], "alias", f"shared alias '{alias}'"))
            elif len(auth_roots) >= 2:
                for i, a in enumerate(auth_roots):
                    for b in auth_roots[i + 1:]:
                        overlaps.append((a, b, alias))
                if weak:
                    ambiguous[alias] = set(auth_roots)       # weak mention cannot pick a side
            else:
                for w in weak[1:]:
                    if uf.union(weak[0], w):
                        merges.append(MergeRecord([weak[0], w], "alias", f"shared alias '{alias}'"))

    def _apply_fuzzy(self, group, ents, uf, merges):
        auth_names = [(normalize_alias(n), e.key) for e in group if e.authoritative for n in e.all_names()]
        auth_names = [(n, k) for n, k in auth_names if len(n) >= self._min_len]
        for e in group:
            if e.authoritative or uf.auth_count[uf.find(e.key)]:
                continue
            best: tuple[float, Optional[str]] = (0.0, None)
            for n in {normalize_alias(a) for a in e.all_names()}:
                if len(n) < self._min_len:
                    continue
                for an, ak in auth_names:
                    if abs(len(an) - len(n)) > 2 or an[0] != n[0] or an == n:
                        continue
                    score = SequenceMatcher(None, n, an).ratio()
                    if score > best[0]:
                        best = (score, ak)
            if best[1] and best[0] >= self._fuzzy and uf.union(best[1], e.key):
                merges.append(MergeRecord([best[1], e.key], "fuzzy", f"similarity {best[0]:.2f}", best[0]))

    # -- output -------------------------------------------------------------------------------
    def _materialize(self, ents, uf, merges, overlaps, ambiguous) -> Resolution:
        comps: dict[str, list[str]] = defaultdict(list)
        for k in ents:
            comps[uf.find(k)].append(k)
        canonical: dict[str, Entity] = {}
        mapping: dict[str, str] = {}
        for members in comps.values():
            chosen = self._choose_canonical([ents[m] for m in members])
            merged = ents[chosen]
            for m in members:
                if m != chosen:
                    merged = self._combine(merged, ents[m], chosen)
                    merged.merged_from = sorted({*merged.merged_from, m})
                mapping[m] = chosen
            canonical[chosen] = merged
        for e in canonical.values():                         # drop aliases that equal the display name
            e.aliases = [a for a in e.aliases if a.casefold() != e.name.casefold()]
        seen, ov = set(), []
        for a, b, alias in overlaps:
            ca, cb = mapping[a], mapping[b]
            if ca != cb and (ca, cb, alias) not in seen:
                seen.add((ca, cb, alias))
                ov.append((ca, cb, alias))
        amb = {al: sorted({mapping[k] for k in ks}) for al, ks in ambiguous.items()}
        return Resolution(canonical, mapping, merges, ov, amb)

    def _choose_canonical(self, members: list[Entity]) -> str:
        auth = [m for m in members if m.authoritative] or members
        ranked = sorted(auth, key=lambda e: (e.key not in self._preferred, e.key))
        return ranked[0].key

    @staticmethod
    def _combine(a: Entity, b: Entity, key: str) -> Entity:
        aliases = list(dict.fromkeys([*a.aliases, a.name if b.name != a.name else "", *b.aliases,
                                      b.name if b.name != a.name else ""]))
        ext = {k: list(v) for k, v in a.external_ids.items()}
        for k, v in b.external_ids.items():
            ext[k] = list(dict.fromkeys([*ext.get(k, []), *v]))
        firsts = [d for d in (a.first_seen, b.first_seen) if d]
        lasts = [d for d in (a.last_seen, b.last_seen) if d]
        return Entity(key=key, type=a.type, name=a.name, aliases=[x for x in aliases if x],
                      external_ids=ext, description=a.description or b.description,
                      first_seen=min(firsts) if firsts else None, last_seen=max(lasts) if lasts else None,
                      authoritative=a.authoritative or b.authoritative, attrs={**b.attrs, **a.attrs},
                      merged_from=sorted({*a.merged_from, *b.merged_from}))
