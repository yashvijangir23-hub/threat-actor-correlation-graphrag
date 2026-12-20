"""CTI blog scraper: RSS/Atom feed -> Article (title, url, date, clean paragraphs). IO only, no analysis."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from bs4 import BeautifulSoup

from tgrag.utils.http import HttpClient
from tgrag.utils.timeutil import parse_ts


@dataclass
class FeedConfig:
    name: str
    url: str


@dataclass
class Article:
    url: str
    title: str
    published: Optional[datetime]
    paragraphs: list[str] = field(default_factory=list)
    source: str = ""


_NS = {"atom": "http://www.w3.org/2005/Atom", "content": "http://purl.org/rss/1.0/modules/content/"}


def parse_feed(xml_text: str) -> list[tuple[str, str, Optional[datetime]]]:
    """Return (title, link, published) for RSS 2.0 and Atom feeds."""
    root = ET.fromstring(xml_text)
    items = []
    for it in root.iter("item"):
        items.append((it.findtext("title", "").strip(), it.findtext("link", "").strip(),
                      parse_ts(it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date"))))
    for en in root.findall("atom:entry", _NS):
        link_el = en.find("atom:link[@rel='alternate']", _NS)
        if link_el is None:                      # NB: Element truthiness depends on children, so test None
            link_el = en.find("atom:link", _NS)
        items.append((en.findtext("atom:title", "", _NS).strip(),
                      (link_el.get("href") if link_el is not None else "") or "",
                      parse_ts(en.findtext("atom:published", None, _NS) or en.findtext("atom:updated", None, _NS))))
    return [i for i in items if i[1]]


def extract_paragraphs(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    paras = [re.sub(r"\s+", " ", p.get_text(" ", strip=True)) for p in root.find_all(["p", "li", "h2", "h3"])]
    return [p for p in paras if len(p) >= 40]


class BlogIngestor:
    def __init__(self, http: HttpClient, feeds: list[FeedConfig], max_per_feed: int = 15):
        self._http, self._feeds, self._max = http, feeds, max_per_feed

    def ingest(self) -> list[Article]:
        articles: list[Article] = []
        for feed in self._feeds:
            try:
                resp = self._http.get(feed.url)
                if resp.status != 200:
                    continue
                entries = parse_feed(resp.text)[: self._max]
            except Exception:           # one broken feed must not sink the whole build
                continue
            for title, link, published in entries:
                art = self._fetch_article(feed.name, title, link, published)
                if art:
                    articles.append(art)
        return articles

    def _fetch_article(self, source: str, title: str, url: str, published) -> Optional[Article]:
        try:
            resp = self._http.get(url)
        except Exception:
            return None
        if resp.status != 200:
            return None
        paras = extract_paragraphs(resp.text)
        return Article(url, title, published, paras, source) if paras else None
