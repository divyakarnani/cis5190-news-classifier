"""Step 1 - collect article links from Fox News or NBC News via their public XML sitemaps.

Both sites list their sitemaps in robots.txt. Reading a sitemap page returns thousands of
article URLs in a single request, so this is far lighter on the sites than crawling HTML pages.

Usage:
    python scrape_links.py --source fox --since 2024-01-01
    python scrape_links.py --source nbc --since 2024-01-01
Output: data/<source>_links.csv with columns url, source, section, lastmod, slug, headline
"""

import argparse
import csv
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from lxml import etree

from common import (DEFAULT_UA, SOURCES, PoliteSession, RobotsDisallowed, maybe_gunzip,
                    normalize_url, reduce_url, section_of)

FOX_INDEX = "https://www.foxnews.com/sitemap.xml"
NBC_INDEX = "https://www.nbcnews.com/sitemap/nbcnews/sitemap-index"

FOX_EXCLUDE_SECTIONS = {"video", "category", "shows", "person", "personalities", "videos"}
NBC_EXCLUDE_SECTIONS = {"video", "select", "shopping", "pages", "information", "tips", "author",
                        "specials", "podcasts", "slideshow", "slideshows", "widget", "search"}
NBC_ARTICLE_RE = re.compile(r"-(?:rcna|ncna|n)\d+$")
# sub-sitemaps of the NBC index that never hold news articles
NBC_SKIP_SITEMAP_RE = re.compile(r"video|select|curation|election|slideshow|image|topic|author|"
                                 r"section|tag|shop|podcast", re.I)


# --------------------------------------------------------------------------- #
# sitemap parsing
# --------------------------------------------------------------------------- #
def _local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def parse_sitemap(content: bytes):
    """Return ('index'|'urlset', [ {loc, lastmod, title} ... ])."""
    root = etree.fromstring(maybe_gunzip(content), parser=etree.XMLParser(recover=True, huge_tree=True))
    if root is None:
        return "urlset", []
    kind = "index" if _local(root.tag) == "sitemapindex" else "urlset"
    entries = []
    for node in root:
        e = {"loc": "", "lastmod": "", "title": ""}
        for el in node.iter():
            name = _local(el.tag)
            text = (el.text or "").strip()
            if name == "loc" and not e["loc"] and el.getparent() is node:
                e["loc"] = text
            elif name == "lastmod" and el.getparent() is node:
                e["lastmod"] = text
            elif name == "publication_date" and not e["lastmod"]:
                e["lastmod"] = text
            elif name == "title" and _local(el.getparent().tag) == "news":
                e["title"] = text  # Google-News sitemaps carry the headline for free
        if e["loc"]:
            entries.append(e)
    return kind, entries


def parse_date(s: str):
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    for fmt in (None, "%Y-%m-%d"):
        try:
            d = datetime.fromisoformat(s) if fmt is None else datetime.strptime(s[:10], fmt)
            return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def url_date_key(url: str):
    """(year, month, day) found in a sitemap URL like .../sitemap-2025-03 or ...?yyyy=2025&mm=03."""
    nums = re.findall(r"(?<!\d)(20\d{2})(?:[-_/]?(\d{2}))?(?:[-_/]?(\d{2}))?(?!\d)", url)
    if not nums:
        return None
    y, m, d = nums[-1]
    return (int(y), int(m or 0), int(d or 0))


# --------------------------------------------------------------------------- #
# article filters
# --------------------------------------------------------------------------- #
def is_article(url: str, source: str) -> bool:
    p = urlparse(url)
    if p.netloc.lower().removeprefix("www.") != SOURCES[source]["host"].removeprefix("www."):
        return False
    segs = [s for s in p.path.split("/") if s]
    if len(segs) < 2:
        return False
    slug_words = [w for w in reduce_url(url).strip("/").split("-") if w]
    if len(slug_words) < 3:
        return False
    if source == "fox":
        return segs[0] not in FOX_EXCLUDE_SECTIONS
    return segs[0] not in NBC_EXCLUDE_SECTIONS and bool(NBC_ARTICLE_RE.search(segs[-1]))


# --------------------------------------------------------------------------- #
# sitemap discovery (returns child sitemap URLs, newest first)
# --------------------------------------------------------------------------- #
def fox_children(sess):
    _, entries = parse_sitemap(sess.get(FOX_INDEX).content)
    pages = []
    for e in entries:
        q = parse_qs(urlparse(e["loc"]).query)
        if q.get("type", [""])[0] == "articles":
            pages.append((int(q.get("page", ["1"])[0]), e["loc"]))
    return [loc for _, loc in sorted(pages)]  # page 1 = most recently modified


def sort_newest_first(entries):
    def key(e):
        d = url_date_key(e["loc"])
        if d:
            return d
        lm = parse_date(e["lastmod"])
        return (lm.year, lm.month, lm.day) if lm else (0, 0, 0)
    return [e["loc"] for e in sorted(entries, key=key, reverse=True)]


def nbc_filter_children(entries):
    kept = [e for e in entries if not NBC_SKIP_SITEMAP_RE.search(e["loc"])]
    article_like = [e for e in kept if "article" in e["loc"].lower()]
    return sort_newest_first(article_like or kept)


# --------------------------------------------------------------------------- #
# main crawl
# --------------------------------------------------------------------------- #
def collect(source, sess, since, until, max_sitemaps, max_links):
    if source == "fox":
        queue, ordered = fox_children(sess), True
    else:
        kind, entries = parse_sitemap(sess.get(NBC_INDEX).content)
        queue = nbc_filter_children(entries) if kind == "index" else [NBC_INDEX]
        ordered = False
        print(f"  NBC index lists {len(entries)} sitemaps; {len(queue)} kept after filtering")
        for loc in queue[:8]:
            print(f"    e.g. {loc}")

    rows, seen, visited, n_fetched = [], set(), set(), 0
    since_key = (since.year, since.month, 0)

    while queue and n_fetched < max_sitemaps and (not max_links or len(rows) < max_links):
        loc = queue.pop(0)
        if loc in visited:
            continue
        visited.add(loc)
        dk = url_date_key(loc)
        if dk and dk[1] and (dk[0], dk[1], 0) < since_key:
            print(f"  skip (before --since by name): {loc}")
            continue
        try:
            r = sess.get(loc)
        except RobotsDisallowed as e:
            print(f"  ROBOTS: {e}")
            continue
        n_fetched += 1
        if r.status_code != 200:
            print(f"  HTTP {r.status_code}: {loc}")
            continue
        kind, entries = parse_sitemap(r.content)
        if kind == "index":
            children = nbc_filter_children(entries) if source == "nbc" else [e["loc"] for e in entries]
            print(f"  {loc} is a nested index with {len(children)} sitemaps")
            queue = children + queue
            continue

        added, dated, too_old = 0, 0, 0
        for e in entries:
            d = parse_date(e["lastmod"])
            if d:
                dated += 1
                if d < since:
                    too_old += 1
                    continue
                if until and d >= until:
                    continue
            url = normalize_url(e["loc"])
            if url in seen or not is_article(url, source):
                continue
            seen.add(url)
            rows.append({
                "url": url,
                "source": SOURCES[source]["label"],
                "section": section_of(url),
                "lastmod": d.date().isoformat() if d else "",
                "slug": reduce_url(url),
                "headline": e["title"],
            })
            added += 1
        print(f"  [{n_fetched}] {loc}: {len(entries)} entries, +{added} articles (total {len(rows)})")
        if ordered and dated and too_old == dated:
            print("  reached --since date; stopping")
            queue = []
            break
    if queue and n_fetched >= max_sitemaps:
        print(f"  NOTE: stopped at --max-sitemaps {max_sitemaps} with {len(queue)} sitemaps left; "
              "raise --max-sitemaps to go further back in time")
    return rows[:max_links] if max_links else rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--since", default="2024-01-01", help="keep articles modified on/after this date")
    ap.add_argument("--until", default="", help="keep articles modified before this date (optional)")
    ap.add_argument("--max-sitemaps", type=int, default=60, help="max sitemap files to download")
    ap.add_argument("--max-links", type=int, default=0, help="stop after this many links (0 = no cap)")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests (plus jitter)")
    ap.add_argument("--user-agent", default=DEFAULT_UA)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    since = parse_date(args.since)
    until = parse_date(args.until) if args.until else None
    out = Path(args.out or f"data/{args.source}_links.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    sess = PoliteSession(user_agent=args.user_agent, delay=args.delay)
    print(f"Collecting {args.source} links since {since.date()} as {args.user_agent!r}")
    try:
        rows = collect(args.source, sess, since, until, args.max_sitemaps, args.max_links)
    except RobotsDisallowed as e:
        sys.exit(f"Stopped: {e}")

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["url", "source", "section", "lastmod", "slug", "headline"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} links to {out} ({sess.n_requests} HTTP requests)")


if __name__ == "__main__":
    main()
