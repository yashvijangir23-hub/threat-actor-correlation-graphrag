"""Domain model shared by every component.

This module is the only thing components have in common: ingestors *emit* these types,
the resolver/builder/graph *consume* them. No component imports another component's internals.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from urllib.parse import urlparse

from tgrag.utils.timeutil import format_ts, parse_ts


class NodeType(str, Enum):
    THREAT_ACTOR = "threat_actor"
    CAMPAIGN = "campaign"
    TECHNIQUE = "technique"
    SOFTWARE = "software"
    VULNERABILITY = "vulnerability"
    REPORT = "report"


class Predicate(str, Enum):
    USES = "uses"
    ATTRIBUTED_TO = "attributed_to"
    EXPLOITS = "exploits"
    MENTIONS = "mentions"
    SUBTECHNIQUE_OF = "subtechnique_of"
    OVERLAPS_WITH = "overlaps_with"


class SourceType(str, Enum):
    MITRE = "mitre"
    NVD = "nvd"
    BLOG = "blog"
    CURATED = "curated"


def make_key(node_type: NodeType, ident: str) -> str:
    return f"{node_type.value}:{ident}"


def key_type(key: str) -> NodeType:
    return NodeType(key.split(":", 1)[0])


@dataclass(frozen=True)
class Evidence:
    """One observation supporting an edge. Confidence is *derived* from evidence at query time."""

    source_type: SourceType
    source_id: str                      # stable id of the supporting object / document
    observed_at: datetime               # when the behaviour was reported/observed (drives decay)
    url: str = ""
    snippet: str = ""
    weight_scale: float = 1.0           # e.g. <1 for weaker, article-level inference

    @property
    def group(self) -> str:
        """Independence group: evidence from the same group is not counted as corroboration."""
        if self.source_type is SourceType.BLOG and self.url:
            return f"blog:{urlparse(self.url).netloc}"
        return self.source_type.value

    def dedupe_key(self) -> tuple[str, str]:
        return (self.source_type.value, self.source_id)

    def to_dict(self) -> dict[str, Any]:
        return {"source_type": self.source_type.value, "source_id": self.source_id,
                "observed_at": format_ts(self.observed_at), "url": self.url,
                "snippet": self.snippet, "weight_scale": self.weight_scale}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Evidence":
        return cls(SourceType(d["source_type"]), d["source_id"], parse_ts(d["observed_at"]),
                   d.get("url", ""), d.get("snippet", ""), float(d.get("weight_scale", 1.0)))


@dataclass
class Entity:
    key: str
    type: NodeType
    name: str
    aliases: list[str] = field(default_factory=list)
    external_ids: dict[str, list[str]] = field(default_factory=dict)
    description: str = ""
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    authoritative: bool = True          # False => mined from free text, may be merged/aliased
    attrs: dict[str, Any] = field(default_factory=dict)
    merged_from: list[str] = field(default_factory=list)

    def all_names(self) -> list[str]:
        seen, out = set(), []
        for n in [self.name, *self.aliases]:
            if n and n.casefold() not in seen:
                seen.add(n.casefold())
                out.append(n)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "type": self.type.value, "name": self.name,
                "aliases": self.aliases, "external_ids": self.external_ids,
                "description": self.description, "first_seen": format_ts(self.first_seen),
                "last_seen": format_ts(self.last_seen), "authoritative": self.authoritative,
                "attrs": self.attrs, "merged_from": self.merged_from}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Entity":
        return cls(d["key"], NodeType(d["type"]), d["name"], list(d.get("aliases", [])),
                   {k: list(v) for k, v in d.get("external_ids", {}).items()},
                   d.get("description", ""), parse_ts(d.get("first_seen")),
                   parse_ts(d.get("last_seen")), d.get("authoritative", True),
                   d.get("attrs", {}), list(d.get("merged_from", [])))


@dataclass(frozen=True)
class Assertion:
    """A claim 'subject --predicate--> object' backed by one piece of evidence."""

    subject: str
    predicate: Predicate
    object: str
    evidence: Evidence


@dataclass
class Document:
    """A retrievable text chunk linked to the entities it talks about."""

    id: str
    source_type: SourceType
    title: str
    text: str
    url: str = ""
    published: Optional[datetime] = None
    entity_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "source_type": self.source_type.value, "title": self.title,
                "text": self.text, "url": self.url, "published": format_ts(self.published),
                "entity_keys": self.entity_keys}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Document":
        return cls(d["id"], SourceType(d["source_type"]), d["title"], d["text"], d.get("url", ""),
                   parse_ts(d.get("published")), list(d.get("entity_keys", [])))


@dataclass
class IngestBatch:
    """What every ingestion/analysis stage returns; the pipeline concatenates batches."""

    entities: list[Entity] = field(default_factory=list)
    assertions: list[Assertion] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)

    def extend(self, other: "IngestBatch") -> "IngestBatch":
        self.entities += other.entities
        self.assertions += other.assertions
        self.documents += other.documents
        return self


def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]
