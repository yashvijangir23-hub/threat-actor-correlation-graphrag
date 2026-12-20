"""Build pipeline: the single orchestrator that wires independent components together."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from tgrag.config import Settings
from tgrag.extract.analyzer import ReportAnalyzer
from tgrag.extract.gazetteer import Gazetteer
from tgrag.graph.builder import GraphBuilder
from tgrag.graph.knowledge_graph import DocumentStore, KnowledgeGraph
from tgrag.ingest.blogs import Article, BlogIngestor, FeedConfig
from tgrag.ingest.mitre import MitreIngestor, load_bundle
from tgrag.ingest.nvd import NvdIngestor
from tgrag.models import IngestBatch, NodeType, key_type
from tgrag.resolution.resolver import EntityResolver, MergeHint, Resolution
from tgrag.utils.http import CachedHttpClient, HttpClient, download_file

log = logging.getLogger("tgrag.pipeline")


def load_ambiguous(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}


def load_hints(path: Path) -> list[MergeHint]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [MergeHint(NodeType(g["type"]), tuple(g["names"]), g.get("canonical"), g.get("note", ""))
            for g in data.get("merge_groups", [])]


def load_feeds(path: Path) -> list[FeedConfig]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [FeedConfig(f["name"], f["url"]) for f in data.get("feeds", [])]


@dataclass
class BuildReport:
    graph_stats: dict
    merges: int
    overlaps: int
    articles: int
    cves_enriched: int
    documents: int


class BuildPipeline:
    def __init__(self, settings: Settings, http: Optional[HttpClient] = None,
                 mitre_objects: Optional[list[dict]] = None, articles: Optional[list[Article]] = None):
        self.s = settings
        self._http = http
        self._mitre_objects, self._articles = mitre_objects, articles    # injection points (tests / samples)

    @property
    def http(self) -> HttpClient:
        if self._http is None:
            self._http = CachedHttpClient(self.s.path("paths.cache_dir") / "http",
                                          min_interval=float(self.s.get("blogs.request_delay_seconds", 2.0)))
        return self._http

    def run(self, use_blogs: bool = True, use_nvd: bool = True) -> tuple[KnowledgeGraph, DocumentStore, BuildReport]:
        batch = self._ingest_mitre()
        resolver = EntityResolver(load_hints(self.s.path("resolution.hints_file")),
                                  float(self.s.get("resolution.fuzzy_threshold", 0.93)))
        first_pass = resolver.resolve(batch.entities)               # gives the gazetteer a clean alias table
        articles = self._collect_articles() if use_blogs else []
        if articles:
            gaz = Gazetteer(first_pass.canonical.values(), load_ambiguous(self.s.root / "data" / "ambiguous_aliases.txt"))
            analyzer = ReportAnalyzer(gaz, float(self.s.get("analysis.article_level_weight", 0.6)))
            for art in articles:
                batch.extend(analyzer.analyze(art))
        resolution = resolver.resolve(batch.entities)               # now also merges weak cluster names
        enriched = 0
        if use_nvd:
            nvd_batch = self._enrich_cves(batch, resolution)
            enriched = len(nvd_batch.entities)
            batch.extend(nvd_batch)
            resolution = resolver.resolve(batch.entities)
        graph, docs = GraphBuilder(resolution).build(batch)
        rep = BuildReport(graph.stats(), len(resolution.merges), len(resolution.overlaps), len(articles), enriched,
                          len(docs.documents))
        return graph, docs, rep

    # -- stages -------------------------------------------------------------------------------
    def _ingest_mitre(self) -> IngestBatch:
        objs = self._mitre_objects
        if objs is None:
            src = str(self.s.get("mitre.source"))
            path = Path(src) if not src.startswith("http") else download_file(
                src, self.s.path("paths.cache_dir") / "mitre" / Path(src).name)
            if not path.is_absolute() and not path.exists():
                path = self.s.root / path
            objs = load_bundle(path)
        return MitreIngestor(objs, bool(self.s.get("mitre.include_software", True))).ingest()

    def _collect_articles(self) -> list[Article]:
        if self._articles is not None:
            return self._articles
        feeds = load_feeds(self.s.path("blogs.feeds_file"))
        return BlogIngestor(self.http, feeds, int(self.s.get("blogs.max_articles_per_feed", 15))).ingest()

    def _enrich_cves(self, batch: IngestBatch, resolution: Resolution) -> IngestBatch:
        wanted = {resolution.remap(k).split(":", 1)[1] for a in batch.assertions for k in (a.subject, a.object)
                  if key_type(k) is NodeType.VULNERABILITY}
        have = {e.key.split(":", 1)[1] for e in batch.entities if e.type is NodeType.VULNERABILITY}
        todo = sorted(wanted - have)
        if not todo:
            return IngestBatch()
        log.info("enriching %d CVEs from NVD", len(todo))
        interval = 0.7 if self.s.nvd_api_key else 6.5               # stay under NVD rate limits
        http = self.http
        if isinstance(http, CachedHttpClient):
            http.min_interval = interval
        return NvdIngestor(http, self.s.get("nvd.base_url"), self.s.nvd_api_key,
                           int(self.s.get("nvd.max_cves", 300))).ingest(todo)
