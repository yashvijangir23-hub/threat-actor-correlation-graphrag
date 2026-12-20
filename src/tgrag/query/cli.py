"""Command-line interface:  tgrag build | ask | actor | related | compare | aliases | stats"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Optional

from tgrag.config import load_settings
from tgrag.models import NodeType
from tgrag.utils.timeutil import parse_ts


def _as_of(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    dt = parse_ts(value)
    if dt is None:
        raise SystemExit(f"Bad --as-of date: {value}")
    return dt


def cmd_build(args, settings) -> int:
    from tgrag.pipeline import BuildPipeline
    from tgrag.utils.http import SampleHttpClient
    overrides = {}
    http = None
    if args.sample:
        overrides = {"mitre": {"source": "data/samples/mini_attack.json"},
                     "blogs": {"feeds_file": "config/feeds.sample.yaml"}}
        settings = load_settings(args.config, overrides)
        http = SampleHttpClient(settings.root / "data" / "samples")
    pipe = BuildPipeline(settings, http=http)
    graph, docs, rep = pipe.run(use_blogs=not args.no_blogs, use_nvd=not args.no_nvd)
    out = settings.path("paths.store_dir")
    graph.save(out)
    docs.save(out)
    print(json.dumps({"store": str(out), "articles": rep.articles, "cves_enriched": rep.cves_enriched,
                      "alias_merges": rep.merges, "alias_overlaps": rep.overlaps, "documents": rep.documents,
                      **rep.graph_stats}, indent=2))
    return 0


def cmd_serve(args, settings) -> int:
    import uvicorn
    from tgrag.query.runtime import load_service
    from tgrag.web.api import create_app
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(create_app(load_service(settings)), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_query(args, settings) -> int:
    from tgrag.query.runtime import load_service
    svc = load_service(settings)
    as_of = _as_of(getattr(args, "as_of", None))
    g, eng = svc.g, svc.engine

    if args.command == "ask":
        ans = svc.ask(args.question, as_of)
        print(ans.text)
        if args.show_evidence:
            print("\n--- facts ---", *ans.facts, sep="\n")
        return 0
    if args.command == "stats":
        print(json.dumps(g.stats(), indent=2))
        return 0

    key = svc.find_entity(args.name)
    if not key:
        print(f"No entity found for '{args.name}'.", file=sys.stderr)
        return 1
    ent = g.entity(key)
    if args.command == "aliases":
        print(f"{ent.name} [{key}]\n  aliases: {', '.join(ent.aliases) or '-'}\n  ids: {ent.external_ids}\n  merged_from: {ent.merged_from or '-'}")
    elif args.command == "actor":
        print(f"{ent.name}  ({', '.join(ent.aliases[:8])})")
        for f in eng.profile_facts(key, as_of, args.min_confidence, args.per_type):
            print(" ", f.line())
    elif args.command == "related":
        for k, s in eng.related(key, None, as_of, args.top):
            print(f"  {s:.3f}  {g.entity(k).name}")
    elif args.command == "compare":
        other = svc.find_entity(args.other)
        if not other:
            print(f"No entity found for '{args.other}'.", file=sys.stderr)
            return 1
        print(f"similarity {eng.similarity(key, other, as_of):.3f}")
        for k, c in eng.shared(key, other, as_of, args.top):
            print(f"  {c:.2f}  {g.entity(k).name}  ({k.split(':')[0]})")
    elif args.command == "explain":
        other = svc.find_entity(args.other)
        if not other:
            print(f"No entity found for '{args.other}'.", file=sys.stderr)
            return 1
        for e in g.out_edges(key):
            if e.object == other:
                print(f"{ent.name} --{e.predicate.value}--> {g.entity(other).name}: conf {eng.conf(e, as_of):.3f}")
                for row in eng.scorer.explain(e.evidence, e.predicate, as_of):
                    print(f"   {row['group']:<28} {row['observed_at']} age={row['age_days']}d score={row['score']}  {row['snippet'][:90]}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="tgrag", description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="ingest sources and build the knowledge graph")
    b.add_argument("--sample", action="store_true", help="offline demo using bundled sample data")
    b.add_argument("--no-blogs", action="store_true")
    b.add_argument("--no-nvd", action="store_true")

    q = sub.add_parser("ask", help="natural-language question")
    q.add_argument("question")
    q.add_argument("--show-evidence", action="store_true")
    for name, helptext in (("actor", "profile of an actor/campaign"), ("aliases", "show aliases/IDs"),
                           ("related", "most similar actors"), ("compare", "compare two actors"),
                           ("explain", "show evidence/decay behind one edge")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("name")
        if name in ("compare", "explain"):
            p.add_argument("other")
        p.add_argument("--top", type=int, default=10)
        p.add_argument("--per-type", type=int, default=8)
        p.add_argument("--min-confidence", type=float, default=0.1)
    sub.add_parser("stats")
    sv = sub.add_parser("serve", help="start the web UI + API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    for p in sub.choices.values():
        if p.prog.split()[-1] != "build":
            p.add_argument("--as-of", help="evaluate confidence as of this date (YYYY-MM-DD)")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    settings = load_settings(args.config)
    if args.command == "serve":
        return cmd_serve(args, settings)
    return cmd_build(args, settings) if args.command == "build" else cmd_query(args, settings)


if __name__ == "__main__":
    sys.exit(main())
