"""Turns a scraped Article into entities/assertions/documents. Pure function of (article, gazetteer)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

from tgrag.extract.gazetteer import Gazetteer
from tgrag.extract.patterns import CLUSTER_RE, CVE_RE, TECHNIQUE_RE
from tgrag.ingest.blogs import Article
from tgrag.models import (Assertion, Document, Entity, Evidence, IngestBatch, NodeType, Predicate,
                          SourceType, make_key, short_hash)
from tgrag.utils.text import clip, normalize_alias

ACTOR_LIKE = (NodeType.THREAT_ACTOR, NodeType.CAMPAIGN)


def _ktype(key: str) -> str:
    return key.split(":", 1)[0]


class ReportAnalyzer:
    def __init__(self, gazetteer: Gazetteer, article_level_weight: float = 0.6, chunk_chars: int = 900):
        self._gaz, self._alw, self._chunk = gazetteer, article_level_weight, chunk_chars

    def analyze(self, art: Article) -> IngestBatch:
        report_key = make_key(NodeType.REPORT, short_hash(art.url))
        when = art.published
        batch = IngestBatch()
        if when is None:
            return batch                                   # undated reports cannot be decayed reliably
        batch.entities.append(Entity(report_key, NodeType.REPORT, art.title, description=clip(" ".join(art.paragraphs), 400),
                                     first_seen=when, last_seen=when, authoritative=False,
                                     attrs={"url": art.url, "source": art.source}))
        para_hits = [self._scan(p) for p in art.paragraphs]
        for hits in para_hits:                              # weak actors for cluster names unknown to the gazetteer
            for name in hits["clusters"]:
                batch.entities.append(self._weak_actor(name))
        all_keys = OrderedDict.fromkeys(k for h in para_hits for k in h["keys"])
        for k in all_keys:
            batch.assertions.append(Assertion(report_key, Predicate.MENTIONS, k, self._ev(art, "", 1.0)))

        # same-paragraph co-occurrence = strong; article-level = weaker
        pair_best: dict[tuple[str, Predicate, str], Assertion] = {}
        for p, hits in zip(art.paragraphs, para_hits):
            self._link(pair_best, hits["actors"], hits["objects"], art, p, 1.0)
        article_actors = OrderedDict.fromkeys(a for h in para_hits for a in h["actors"])
        if len(article_actors) == 1:                        # unambiguous article subject
            actor = next(iter(article_actors))
            objects = OrderedDict.fromkeys(o for h in para_hits for o in h["objects"])
            self._link(pair_best, [actor], list(objects), art, art.title, self._alw)
        batch.assertions.extend(pair_best.values())
        batch.documents.extend(self._documents(art, report_key, para_hits))
        return batch

    # -- helpers ------------------------------------------------------------------------------
    def _scan(self, text: str) -> dict:
        mentions = self._gaz.find(text)
        keys = list(OrderedDict.fromkeys(m.key for m in mentions))
        clusters = []
        for m in CLUSTER_RE.finditer(text):
            if not self._gaz.resolve_name(m.group(0)):
                clusters.append(m.group(0))
        weak_keys = [self._weak_actor(c).key for c in clusters]
        cves = [make_key(NodeType.VULNERABILITY, c.upper()) for c in OrderedDict.fromkeys(CVE_RE.findall(text))]
        techs = [make_key(NodeType.TECHNIQUE, t) for t in OrderedDict.fromkeys(TECHNIQUE_RE.findall(text))]
        actors = [k for k in keys if _ktype(k) in ("threat_actor", "campaign")] + weak_keys
        objects = [k for k in keys if _ktype(k) == "software"] + cves + techs
        return {"keys": keys + weak_keys + cves + techs, "actors": list(OrderedDict.fromkeys(actors)),
                "objects": list(OrderedDict.fromkeys(objects)), "clusters": clusters}

    @staticmethod
    def _weak_actor(name: str) -> Entity:
        norm = normalize_alias(name)
        return Entity(make_key(NodeType.THREAT_ACTOR, f"~{norm}"), NodeType.THREAT_ACTOR, name.upper().replace(" ", ""),
                      aliases=[name], authoritative=False)

    def _ev(self, art: Article, snippet: str, scale: float) -> Evidence:
        return Evidence(SourceType.BLOG, art.url, art.published, art.url, clip(snippet, 280), scale)

    def _link(self, store: dict, actors: Iterable[str], objects: Iterable[str], art: Article, text: str, scale: float):
        for a in actors:
            for o in objects:
                pred = Predicate.EXPLOITS if _ktype(o) == "vulnerability" else Predicate.USES
                key = (a, pred, o)
                if key not in store or store[key].evidence.weight_scale < scale:
                    store[key] = Assertion(a, pred, o, self._ev(art, text, scale))

    def _documents(self, art: Article, report_key: str, para_hits: list[dict]) -> list[Document]:
        docs, buf, keys = [], [], OrderedDict()
        def flush():
            if buf:
                text = " ".join(buf)
                docs.append(Document(f"blog:{short_hash(art.url)}:{len(docs)}", SourceType.BLOG, art.title, text,
                                     art.url, art.published, [report_key, *keys]))
        for p, hits in zip(art.paragraphs, para_hits):
            if buf and sum(map(len, buf)) + len(p) > self._chunk:
                flush(); buf.clear(); keys.clear()
            buf.append(p)
            keys.update(OrderedDict.fromkeys(hits["keys"]))
        flush()
        return docs
