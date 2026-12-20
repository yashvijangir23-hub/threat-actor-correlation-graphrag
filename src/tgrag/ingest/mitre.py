"""MITRE ATT&CK (STIX 2.1) -> entities + 'uses' / 'attributed_to' / 'subtechnique_of' assertions."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from tgrag.extract.patterns import CVE_RE
from tgrag.models import (Assertion, Entity, Evidence, IngestBatch, NodeType, Predicate,
                          SourceType, make_key)
from tgrag.utils.timeutil import parse_ts

_TYPE_MAP = {"intrusion-set": NodeType.THREAT_ACTOR, "campaign": NodeType.CAMPAIGN,
             "attack-pattern": NodeType.TECHNIQUE, "malware": NodeType.SOFTWARE,
             "tool": NodeType.SOFTWARE}
_CITATION = re.compile(r"\(Citation:[^)]*\)")


def _attack_id(obj: dict) -> Optional[str]:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return None


def _inactive(obj: dict) -> bool:
    return bool(obj.get("revoked") or obj.get("x_mitre_deprecated"))


def load_bundle(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["objects"] if isinstance(data, dict) else data


class MitreIngestor:
    def __init__(self, objects: Iterable[dict], include_software: bool = True):
        self._objects = list(objects)
        self._include_software = include_software

    def ingest(self) -> IngestBatch:
        batch = IngestBatch()
        stix_to_key: dict[str, str] = {}
        by_stix: dict[str, dict] = {}

        for obj in self._objects:
            node_type = _TYPE_MAP.get(obj.get("type"))
            if node_type is None or _inactive(obj):
                continue
            if node_type is NodeType.SOFTWARE and not self._include_software:
                continue
            aid = _attack_id(obj)
            if not aid:
                continue
            key = make_key(node_type, aid)
            stix_to_key[obj["id"]] = key
            by_stix[obj["id"]] = obj
            batch.entities.append(self._to_entity(obj, key, node_type, aid))

        for obj in self._objects:
            if obj.get("type") != "relationship" or _inactive(obj):
                continue
            a = self._relationship(obj, stix_to_key, by_stix)
            if a:
                batch.assertions.append(a)
            batch.assertions.extend(self._cve_links(obj, stix_to_key))

        # CVEs named in descriptions of actors/campaigns/software (e.g. "exploited CVE-2019-19781")
        for stix_id, obj in by_stix.items():
            key = stix_to_key[stix_id]
            if key.split(":")[0] in ("threat_actor", "campaign", "software"):
                batch.assertions.extend(self._description_cves(obj, key))
        return batch

    # -- entity -------------------------------------------------------------------------------
    def _to_entity(self, obj: dict, key: str, node_type: NodeType, aid: str) -> Entity:
        aliases = [a for a in obj.get("x_mitre_aliases", []) + obj.get("aliases", []) if a]
        desc = _CITATION.sub("", obj.get("description", "") or "").strip()
        attrs: dict[str, Any] = {}
        if node_type is NodeType.TECHNIQUE:
            attrs["is_subtechnique"] = bool(obj.get("x_mitre_is_subtechnique"))
            attrs["tactics"] = [p["phase_name"] for p in obj.get("kill_chain_phases", [])]
        if obj.get("type") in ("malware", "tool"):
            attrs["software_kind"] = obj["type"]
        if node_type in (NodeType.THREAT_ACTOR, NodeType.CAMPAIGN):
            urls = [r.get("url") for r in obj.get("external_references", [])
                    if r.get("source_name") == "mitre-attack"]
            attrs["url"] = urls[0] if urls else ""
        return Entity(key=key, type=node_type, name=obj["name"],
                      aliases=[a for a in aliases if a.casefold() != obj["name"].casefold()],
                      external_ids={"mitre_attack": [aid]}, description=desc,
                      first_seen=parse_ts(obj.get("first_seen") or obj.get("created")),
                      last_seen=parse_ts(obj.get("last_seen") or obj.get("modified")),
                      authoritative=True, attrs=attrs)

    # -- relationships ------------------------------------------------------------------------
    def _evidence(self, rel: dict, src_obj: Optional[dict]) -> Evidence:
        # Behaviour time: campaign last_seen when available, else when MITRE first recorded the link.
        when = parse_ts((src_obj or {}).get("last_seen")) if (src_obj or {}).get("type") == "campaign" else None
        when = when or parse_ts(rel.get("created")) or parse_ts(rel.get("modified"))
        return Evidence(SourceType.MITRE, rel["id"], when,
                        url="https://attack.mitre.org", snippet=_CITATION.sub("", rel.get("description", "") or "")[:300])

    def _relationship(self, rel: dict, stix_to_key: dict, by_stix: dict) -> Optional[Assertion]:
        s, t = stix_to_key.get(rel.get("source_ref")), stix_to_key.get(rel.get("target_ref"))
        if not s or not t:
            return None
        rtype = rel.get("relationship_type")
        predicate = {"uses": Predicate.USES, "attributed-to": Predicate.ATTRIBUTED_TO,
                     "subtechnique-of": Predicate.SUBTECHNIQUE_OF}.get(rtype)
        if predicate is None:
            return None
        return Assertion(s, predicate, t, self._evidence(rel, by_stix.get(rel["source_ref"])))

    def _cve_links(self, rel: dict, stix_to_key: dict) -> list[Assertion]:
        s = stix_to_key.get(rel.get("source_ref"))
        if not s or s.split(":")[0] not in ("threat_actor", "campaign", "software"):
            return []
        return self._scan_cves(rel.get("description", ""), s, rel["id"], parse_ts(rel.get("created")))

    def _description_cves(self, obj: dict, key: str) -> list[Assertion]:
        return self._scan_cves(obj.get("description", ""), key, obj["id"], parse_ts(obj.get("modified")))

    @staticmethod
    def _scan_cves(text: str, key: str, source_id: str, when) -> list[Assertion]:
        out, seen = [], set()
        for m in CVE_RE.finditer(text or ""):
            cve = m.group(0).upper()
            if cve in seen:
                continue
            seen.add(cve)
            start = max(0, m.start() - 120)
            ev = Evidence(SourceType.MITRE, f"{source_id}#{cve}", when, "https://attack.mitre.org",
                          _CITATION.sub("", text[start:m.end() + 80]).strip())
            out.append(Assertion(key, Predicate.EXPLOITS, make_key(NodeType.VULNERABILITY, cve), ev))
        return out
