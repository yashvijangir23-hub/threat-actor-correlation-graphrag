"""Confidence model for edges.

Each Evidence contributes   w = base_weight[source] * weight_scale * max(floor[source], 0.5 ** (age / half_life[predicate]))
Evidence from the same *independence group* (same source type, or same blog domain) counts once (its
strongest item); groups combine with noisy-OR:      conf = 1 - prod(1 - w_g)
=> old or single-source blog claims fade, while claims corroborated by independent sources stay strong.
Confidence is computed at query time for any `as_of` date; nothing is baked into the graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Optional

from tgrag.models import Evidence, Predicate, SourceType
from tgrag.utils.timeutil import age_days, utcnow

DEFAULT_WEIGHT = {SourceType.MITRE: 0.90, SourceType.NVD: 0.95, SourceType.BLOG: 0.50, SourceType.CURATED: 0.70}
DEFAULT_FLOOR = {SourceType.MITRE: 0.50, SourceType.NVD: 0.80, SourceType.BLOG: 0.0, SourceType.CURATED: 0.50}
DEFAULT_HALF_LIFE = {Predicate.USES: 1095, Predicate.ATTRIBUTED_TO: 1825, Predicate.EXPLOITS: 730,
                     Predicate.MENTIONS: 365, Predicate.SUBTECHNIQUE_OF: 36500, Predicate.OVERLAPS_WITH: 3650}


@dataclass
class DecayPolicy:
    base_weight: dict[SourceType, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHT))
    floor: dict[SourceType, float] = field(default_factory=lambda: dict(DEFAULT_FLOOR))
    half_life_days: dict[Predicate, float] = field(default_factory=lambda: dict(DEFAULT_HALF_LIFE))

    @classmethod
    def from_config(cls, cfg: dict) -> "DecayPolicy":
        p = cls()
        p.base_weight.update({SourceType(k): float(v) for k, v in (cfg.get("base_weight") or {}).items()})
        p.floor.update({SourceType(k): float(v) for k, v in (cfg.get("floor") or {}).items()})
        p.half_life_days.update({Predicate(k): float(v) for k, v in (cfg.get("half_life_days") or {}).items()})
        return p


class ConfidenceScorer:
    def __init__(self, policy: Optional[DecayPolicy] = None):
        self.policy = policy or DecayPolicy()

    def evidence_score(self, ev: Evidence, predicate: Predicate, as_of: Optional[datetime] = None) -> float:
        as_of = as_of or utcnow()
        half_life = self.policy.half_life_days.get(predicate, 730.0)
        decay = 0.5 ** (age_days(ev.observed_at, as_of) / half_life)
        decay = max(self.policy.floor.get(ev.source_type, 0.0), decay)
        return min(1.0, self.policy.base_weight.get(ev.source_type, 0.5) * ev.weight_scale * decay)

    def edge_confidence(self, evidences: Iterable[Evidence], predicate: Predicate,
                        as_of: Optional[datetime] = None) -> float:
        best: dict[str, float] = {}
        for ev in evidences:
            s = self.evidence_score(ev, predicate, as_of)
            best[ev.group] = max(best.get(ev.group, 0.0), s)
        miss = 1.0
        for s in best.values():
            miss *= (1.0 - s)
        return 1.0 - miss

    def explain(self, evidences: Iterable[Evidence], predicate: Predicate, as_of: Optional[datetime] = None) -> list[dict]:
        as_of = as_of or utcnow()
        rows = [{"group": e.group, "source_id": e.source_id, "url": e.url, "observed_at": e.observed_at.date().isoformat(),
                 "age_days": round(age_days(e.observed_at, as_of)), "score": round(self.evidence_score(e, predicate, as_of), 3),
                 "snippet": e.snippet} for e in evidences]
        return sorted(rows, key=lambda r: -r["score"])
