# Threat Actor & Campaign Correlation GraphRAG

Correlates threat-actor campaigns across **MITRE ATT&CK** (STIX 2.1), **NVD CVE** records and **scraped CTI blog posts**
in one knowledge graph, then answers analyst questions with graph reasoning + hybrid retrieval + an LLM.

* **Entity resolution** – `APT41`, `Wicked Panda`, `Winnti Group`, `BARIUM`, … collapse into one canonical node
  (curated hints, normalised-alias matching, guarded fuzzy matching; two ATT&CK-ID'd groups are never merged by accident).
* **Confidence with temporal decay** – every edge stores *evidence*, not a number. Confidence is computed at query
  time for any `--as-of` date: half-life decay per relationship type, per-source reliability and floors, and
  noisy-OR corroboration across *independent* sources (same blog domain counts once).
* **GraphRAG query layer** – BM25 + vector retrieval (RRF fusion) seeds a confidence-weighted graph expansion;
  correlation queries (similar actors, shared TTPs/tools/CVEs) feed an LLM that must cite fact ids.
* Runs fully **offline** (bundled sample data, no API key needed); plug in an Anthropic key for LLM-written answers.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt && export PYTHONPATH=src
pytest                              # 40 tests, ~1s

tgrag build --sample               # offline demo: real ATT&CK subset + synthetic blogs/NVD fixtures
tgrag serve                        # web UI + API at http://127.0.0.1:8000
tgrag actor APT41 --per-type 5
tgrag aliases "Winnti Group"       # resolves to the canonical APT41 node
tgrag related APT41 --top 5
tgrag compare APT41 "Lazarus Group"
tgrag explain UNC9999 CVE-2021-44228 --as-of 2029-01-01   # per-evidence decay breakdown
tgrag ask "Which CVEs has Wicked Panda exploited and who else is similar?" --show-evidence
```

Real build (downloads the ~55 MB ATT&CK bundle once, scrapes the feeds in `config/feeds.yaml`, enriches referenced CVEs from NVD):

```bash
cp .env.example .env   # then export NVD_API_KEY / ANTHROPIC_API_KEY (both optional)
tgrag build            # NVD w/o key = ~6.5 s per CVE (cached); with key ~0.7 s. Cap: nvd.max_cves
tgrag build --no-blogs --no-nvd   # ATT&CK only (≈1 s)
```

## Web UI

`tgrag serve` starts a FastAPI server (`src/tgrag/web/api.py`) that also serves a dependency-free single-page UI
(`web/static/index.html`, no CDN, works offline):

* **Explore** - search by any alias, interactive force-directed graph (edge opacity = confidence), click a node to
  re-center, click an edge to see its evidence and how much each item has decayed, plus similar actors per entity.
  The **as-of date** and **minimum confidence** controls re-score the whole graph live.
* **Compare** - confidence-weighted similarity and shared techniques/tools/CVEs for any two actors.
* **Ask** - natural-language questions through the GraphRAG pipeline (LLM answer with an Anthropic key, otherwise the
  retrieved evidence is shown).

API docs are auto-generated at `/docs`. Endpoints: `/api/search`, `/api/entity`, `/api/graph`, `/api/edge`,
`/api/compare`, `/api/ask`, `/api/stats`, `/api/featured`.

## The 13 components (and who may depend on whom)

| # | Component | Module | Responsibility |
|---|-----------|--------|----------------|
| 1 | MITRE ingestor | `ingest/mitre.py` | STIX → entities, `uses`/`attributed_to`/`subtechnique_of`, CVEs named in descriptions |
| 2 | NVD ingestor | `ingest/nvd.py` | CVE API 2.0 → vulnerability entities (CVSS, CWE, KEV flag) |
| 3 | Blog scraper | `ingest/blogs.py` | RSS/Atom → clean article paragraphs (IO only) |
| 4 | Entity extractor | `extract/gazetteer.py`, `patterns.py` | alias dictionary linker + CVE/technique/cluster regexes |
| 5 | Report analyzer | `extract/analyzer.py` | article → mentions, paragraph/article-level co-occurrence assertions, retrievable chunks |
| 6 | Entity resolver | `resolution/resolver.py` | alias unification with authoritative-merge guard |
| 7 | Confidence scorer | `scoring/decay.py` | evidence → time-decayed, corroboration-aware confidence |
| 8 | Graph store | `graph/knowledge_graph.py` | networkx property graph + JSON/JSONL persistence |
| 9 | Graph builder | `graph/builder.py` | batches + resolution → graph and corpus |
| 10 | Hybrid retriever | `retrieval/*` | BM25 + hashing/SBERT embeddings + RRF |
| 11 | Correlation engine | `reasoning/*` | capability vectors, weighted-Jaccard similarity, shared infra, graph expansion |
| 12 | LLM layer | `llm/*` | provider interface (Anthropic / offline) + evidence-citing prompts |
| 13 | Query interface | `query/*`, `web/*`, `pipeline.py` | `QueryService`, CLI, HTTP API + web UI, composition roots |

Coupling rules: components talk only through the dataclasses in `models.py` (`Entity`, `Assertion`+`Evidence`,
`Document`, `IngestBatch`). Ingestors never import the graph; the graph never imports ingestors; the scorer knows only
`Evidence`; the LLM layer is a 1-method protocol; HTTP is injected (`HttpClient`) so everything is testable offline.
Only `pipeline.py` and `query/runtime.py` wire things together.

```
MITRE ─┐                       ┌─> Gazetteer ─> ReportAnalyzer ─┐
NVD ───┼─> IngestBatch ─> Resolver ─(canonical aliases)──────────┤
Blogs ─┘                                                         v
                          GraphBuilder ─> KnowledgeGraph + DocumentStore
                                                │
     question ─> Gazetteer + HybridRetriever ──> seeds ─> expansion/correlation (ConfidenceScorer @ as_of) ─> LLM
```

## Tool evaluation (why these choices)

| Need | Chosen | Considered | Reason |
|------|--------|-----------|--------|
| Graph store | networkx + JSON | Neo4j, Kùzu, RDF/rdflib | Whole ATT&CK graph is ~2k nodes / 20k edges: in-memory is instant, zero infra. `KnowledgeGraph` is a narrow interface so Neo4j/Kùzu can replace it if data grows >10⁶ edges |
| ATT&CK parsing | plain JSON | `stix2`, `mitreattack-python` | Only a handful of STIX types are needed; avoids heavy deps and gives full control over revoked/deprecated filtering |
| Embeddings | hashing (default), SBERT (optional extra) | OpenAI/Voyage APIs | Default must work offline with no download; SBERT drops in via `retrieval.embedder` |
| Lexical | own BM25 | rank_bm25, Elasticsearch | ~30 lines, no dependency |
| LLM | Anthropic REST + offline fallback | LangChain/LlamaIndex | Thin protocol is enough; avoids framework lock-in |
| Entity linking | gazetteer + regex | spaCy NER, LLM extraction | Threat-actor names are out-of-vocabulary for NER; dictionary linking is precise and explainable. An LLM extractor can implement the same `analyze` output later |

## Confidence model

```
score(evidence) = base[source] · weight_scale · max(floor[source], 0.5^(age_days / half_life[predicate]))
confidence(edge) = 1 − Π_groups (1 − max score within group)        # noisy-OR across independent groups
```
Defaults live in `config/settings.yaml`. Example: a blog-only `exploits` edge is 0.49 after 15 days and ~0.1 after three
years; the same edge also asserted by MITRE keeps ≥0.45 because curated knowledge has a floor.

## Honest limitations

* **Not verified live in my build sandbox:** the NVD API and the blog feeds (network was restricted). Both paths are
  covered by fixtures and an injectable HTTP client, but the first real run may need feed URL / selector tweaks.
  ATT&CK ingestion *was* run against the real current bundle (1,947 nodes / 19,752 edges in ~1 s).
* The Anthropic call is unit-tested with a mocked HTTP layer, not against the live API.
* Blog → actor links come from co-occurrence, so they are deliberately low-weight; they are *signals, not attribution*.
* `config/alias_hints.yaml` treats ATT&CK's separate APT41 and Winnti Group as one entity because public reporting
  describes heavy overlap; edit/remove it if you want ATT&CK's stricter separation (they then appear as `overlaps_with`).
* Sample blog and NVD fixtures in `data/samples` are synthetic and exist only for tests/demos.
* Scraped content is subject to each site's terms; only short snippets are stored.

## 6–8 week build plan (as scoped)

1. Wk 1 – ingestion + models (MITRE, NVD, scraper) · 2. Wk 2 – extraction + resolution · 3. Wk 3 – graph + scoring ·
4. Wk 4 – retrieval · 5. Wk 5 – correlation/expansion · 6. Wk 6 – LLM + CLI · 7–8. evaluation set of analyst questions,
Neo4j adapter, SBERT embeddings, scheduled rebuilds, small web UI.

## Extending

* New source → write an ingestor returning an `IngestBatch`; add one stage in `pipeline.py`.
* New decay behaviour → edit `scoring` config or subclass `ConfidenceScorer`.
* New model/provider → implement `LLMClient.complete`.
