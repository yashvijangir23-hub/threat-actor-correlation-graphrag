"""NVD CVE API 2.0 -> vulnerability entities + retrievable descriptions.

NVD accepts one `cveId` per request, so we only enrich CVEs the graph actually references.
Rate limit: ~5 req/30s without an API key, ~50 req/30s with one.
"""
from __future__ import annotations

from typing import Iterable, Optional

from tgrag.models import (Document, Entity, IngestBatch, NodeType, SourceType, make_key)
from tgrag.utils.http import HttpClient
from tgrag.utils.timeutil import parse_ts


class NvdIngestor:
    def __init__(self, http: HttpClient, base_url: str, api_key: Optional[str] = None, max_cves: int = 300):
        self._http, self._url, self._key, self._max = http, base_url, api_key, max_cves

    def ingest(self, cve_ids: Iterable[str]) -> IngestBatch:
        batch = IngestBatch()
        for cve_id in sorted({c.upper() for c in cve_ids})[: self._max]:
            cve = self._fetch(cve_id)
            if cve:
                entity, doc = self._parse(cve)
                batch.entities.append(entity)
                batch.documents.append(doc)
        return batch

    def _fetch(self, cve_id: str) -> Optional[dict]:
        headers = {"apiKey": self._key} if self._key else None
        resp = self._http.get(self._url, params={"cveId": cve_id}, headers=headers)
        if resp.status != 200:
            return None
        vulns = resp.json().get("vulnerabilities", [])
        return vulns[0]["cve"] if vulns else None

    @staticmethod
    def _parse(cve: dict) -> tuple[Entity, Document]:
        cve_id = cve["id"]
        desc = next((d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
        cvss, severity = None, None
        for field_name in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
            metrics = cve.get("metrics", {}).get(field_name)
            if metrics:
                data = metrics[0]["cvssData"]
                cvss, severity = data.get("baseScore"), data.get("baseSeverity") or metrics[0].get("baseSeverity")
                break
        cwes = sorted({d["value"] for w in cve.get("weaknesses", []) for d in w.get("description", [])
                       if d.get("value", "").startswith("CWE-")})
        published, modified = parse_ts(cve.get("published")), parse_ts(cve.get("lastModified"))
        key = make_key(NodeType.VULNERABILITY, cve_id)
        entity = Entity(key=key, type=NodeType.VULNERABILITY, name=cve_id, description=desc,
                        external_ids={"cve": [cve_id]}, first_seen=published, last_seen=modified,
                        attrs={"cvss": cvss, "severity": severity, "cwe": cwes,
                               "known_exploited": bool(cve.get("cisaExploitAdd")),
                               "kev_name": cve.get("cisaVulnerabilityName", "")})
        doc = Document(id=f"nvd:{cve_id}", source_type=SourceType.NVD, title=cve_id,
                       text=f"{cve_id}: {desc} (CVSS {cvss}, {severity})", url=f"https://nvd.nist.gov/vuln/detail/{cve_id}",
                       published=published, entity_keys=[key])
        return entity, doc
