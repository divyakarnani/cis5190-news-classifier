"""Step 2 (optional) - fetch each article page and extract its headline.

One HTTP request per article, so this is slow on purpose (default ~2.5 s per article,
about 1,400 articles/hour). Run it on a sample, and re-run with the same --out to resume.

Usage:
    python scrape_headlines.py --links data/fox_links.csv --limit 2000
    python scrape_headlines.py --links data/nbc_links.csv --limit 2000
Output: data/<source>_headlines.csv with columns url, headline, status
"""

import argparse
import csv
import html
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from common import DEFAULT_UA, PoliteSession, RobotsDisallowed

SUFFIX_RE = re.compile(r"\s*[|\-–—]\s*(Fox News|NBC News|Fox Business|OutKick)\s*$", re.I)


def clean(text: str) -> str:
    text = html.unescape(re.sub(r"\s+", " ", text or "")).strip()
    return SUFFIX_RE.sub("", text).strip()


def extract_headline(page_html: str) -> str:
    soup = BeautifulSoup(page_html, "lxml")
    # Fox News article pages (the selector from the course handout)
    h = soup.find("h1", class_="headline speakable") or soup.find("h1", class_="headline")
    # NBC News article pages
    h = h or soup.find("h1", class_=re.compile(r"article-hero-headline|headline", re.I))
    h = h or soup.find("h1")
    if h and clean(h.get_text(" ")):
        return clean(h.get_text(" "))
    for attrs in ({"property": "og:title"}, {"name": "twitter:title"}):
        m = soup.find("meta", attrs=attrs)
        if m and m.get("content"):
            return clean(m["content"])
    return clean(soup.title.get_text()) if soup.title else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--links", required=True, help="CSV from scrape_links.py")
    ap.add_argument("--limit", type=int, default=1000, help="max articles to fetch this run")
    ap.add_argument("--seed", type=int, default=5190, help="random sample order (reproducible)")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--user-agent", default=DEFAULT_UA)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    links = pd.read_csv(args.links, keep_default_na=False)
    source = links["source"].iloc[0] if len(links) else "unknown"
    out = Path(args.out or f"data/{Path(args.links).stem.replace('_links', '')}_headlines.csv")

    done = set()
    if out.exists():
        done = set(pd.read_csv(out, keep_default_na=False)["url"])
        print(f"Resuming: {len(done)} already in {out}")

    todo = links[(links["headline"] == "") & ~links["url"].isin(done)]
    todo = todo.sample(frac=1, random_state=args.seed).head(args.limit)
    print(f"Fetching headlines for {len(todo)} {source} articles as {args.user_agent!r}")

    sess = PoliteSession(user_agent=args.user_agent, delay=args.delay)
    new_file = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["url", "headline", "status"])
        if new_file:
            w.writeheader()
        ok = 0
        for i, url in enumerate(todo["url"], 1):
            try:
                r = sess.get(url)
                headline = extract_headline(r.text) if r.status_code == 200 else ""
                status = str(r.status_code) if headline or r.status_code != 200 else "no-headline"
            except RobotsDisallowed:
                print(f"robots.txt disallows {url} for this user agent; stopping")
                break
            except Exception as e:  # network errors: record and keep going
                headline, status = "", f"error:{type(e).__name__}"
            w.writerow({"url": url, "headline": headline, "status": status})
            ok += bool(headline)
            if i % 25 == 0 or i == len(todo):
                f.flush()
                print(f"  {i}/{len(todo)}  ({ok} headlines)  last: {headline[:70]!r}")
    print(f"Done. {ok} headlines written to {out}")


if __name__ == "__main__":
    main()
