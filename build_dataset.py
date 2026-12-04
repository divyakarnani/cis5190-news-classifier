"""Step 3 - merge, label, clean and split the dataset.

Merges the course's url_train.csv with the scraped links in data/fox_links.csv and
data/nbc_links.csv, labels every link from its website name, cleans the result (handout
Section 4.3.1), and splits it for internal evaluation.

Labeling and text use submission/preprocess.py, the same code the leaderboard runs, so
`text` here is exactly what the model will see at test time.

Cleaning (in order; url_train rows always win ties against scraped rows):
  1. normalise URLs (https, no query string or trailing slash), drop duplicate URLs
  2. drop scraped commerce pages: Fox `deals`, `outkick-betting`, and "promo code" slugs.
     These are ads, not news. In the scraped data their shopping words are all Fox, but
     in url_train shopping pages are mostly NBC (/select), so keeping them teaches the
     model a correlation that is backwards on test-like data.
  3. drop incomplete inputs: empty headline text (any row), or fewer than --min-words
     words (scraped rows only, since url_train shows short inputs do occur at test time)
  4. drop scraped rows whose headline text already appears in url_train
  5. drop duplicate headline text within an outlet (same story under two sections)
  6. drop headline text that appears under both outlets (same input, conflicting labels)
  7. balance the scraped rows month by month (same number of Fox and NBC links per
     calendar month), so the model can't learn "time period = outlet"

Split (stratified by label, seed --seed, no headline text appears in two splits):
  url_train rows -> 70% train / 15% val / 15% test
  scraped rows   -> 95% train / 5% val_scraped
  test.csv and val.csv contain url_train rows only. url_train is the course's sample of
  the leaderboard's link distribution, and the scraped data differs from it (it has
  almost no NBC video, slideshow or /select shopping pages). So tune on val.csv and
  report test.csv once at the end. val_scraped.csv shows how well the model fits the
  scraped distribution.

Usage:
    python build_dataset.py --existing path/to/url_train.csv
Outputs (in data/):
  dataset_clean.csv           every kept row with its split
  train.csv, val.csv, test.csv, val_scraped.csv
  cleaning_report.txt         counts after every step plus summary statistics
Every CSV starts with a `url` column of full links, so prepare_data and
eval_project_b.py read them directly.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from common import normalize_url, section_of

sys.path.insert(0, str(Path(__file__).resolve().parent / "submission"))
from preprocess import FOX, NBC, clean_headline, label_from_link, reduce_link  # noqa: E402

LABEL_ID = {FOX: 0, NBC: 1}
COMMERCE_SECTIONS = {"deals", "outkick-betting"}
COMMERCE_SLUG = "promo-code"
STOPWORDS = set(
    "a an the of to in on for and or but is are was were be been at by with from as that this it "
    "its his her their he she they we you i not no".split()
)
COLUMNS = ["url", "label", "label_id", "text", "slug", "n_words", "origin", "section", "lastmod", "headline", "split"]


def load_scraped(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    headlines_path = path.with_name(path.name.replace("_links", "_headlines"))
    if headlines_path.exists():  # optional output of scrape_headlines.py
        h = pd.read_csv(headlines_path, keep_default_na=False)
        h = h[h["headline"] != ""].drop_duplicates("url").set_index("url")["headline"]
        missing = df["headline"] == ""
        df.loc[missing, "headline"] = df.loc[missing, "url"].map(h).fillna("")
    return df[["url", "lastmod", "headline"]]


def stratified_split(df: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """Assign each row a split name; proportions hold within each label."""
    out = pd.Series("", index=df.index, dtype=object)
    for _, g in df.groupby("label"):
        idx = g.sample(frac=1, random_state=seed).index
        start = 0
        for i, (name, frac) in enumerate(fractions.items()):
            end = len(idx) if i == len(fractions) - 1 else start + round(frac * len(idx))
            out[idx[start:end]] = name
            start = end
    return out


def counts(df: pd.DataFrame) -> str:
    c = df["label"].value_counts()
    return f"{len(df):>7} rows (Fox {c.get(FOX, 0)}, NBC {c.get(NBC, 0)})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--existing", required=True, help="url_train.csv from the course News project folder")
    ap.add_argument("--fox", default="data/fox_links.csv")
    ap.add_argument("--nbc", default="data/nbc_links.csv")
    ap.add_argument("--balance", choices=["month", "global", "none"], default="month")
    ap.add_argument("--per-source", type=int, default=0, help="cap scraped links per outlet after balancing")
    ap.add_argument("--min-words", type=int, default=3, help="minimum words for scraped headlines")
    ap.add_argument("--val-frac", type=float, default=0.15, help="share of url_train rows for val.csv")
    ap.add_argument("--test-frac", type=float, default=0.15, help="share of url_train rows for test.csv")
    ap.add_argument("--scraped-val-frac", type=float, default=0.05, help="share of scraped rows for val_scraped.csv")
    ap.add_argument("--seed", type=int, default=5190)
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    log = []

    def step(msg, frame):
        log.append(f"{msg:<62} {counts(frame)}")

    # ------------------------------------------------------------------ merge & label
    existing = pd.read_csv(args.existing, keep_default_na=False)[["url"]].assign(origin="url_train", lastmod="", headline="")
    scraped = pd.concat([load_scraped(Path(args.fox)), load_scraped(Path(args.nbc))], ignore_index=True)
    scraped["origin"] = "scraped"
    df = pd.concat([existing, scraped], ignore_index=True)  # url_train first, so it wins ties
    df["url"] = df["url"].map(normalize_url)
    df["label"] = df["url"].map(label_from_link)
    log.append(f"url_train: {counts(existing.assign(label=existing['url'].map(label_from_link)))}")
    log.append(f"scraped:   {counts(scraped.assign(label=scraped['url'].map(label_from_link)))}")
    df = df[df["label"] != ""]
    step("merged and labeled (dropped links from other sites)", df)

    df["section"] = df["url"].map(section_of)
    df["slug"] = df["url"].map(reduce_link)
    df["text"] = df["slug"].map(clean_headline)
    df["n_words"] = df["text"].str.split().str.len().fillna(0).astype(int)

    # ------------------------------------------------------------------ clean
    df = df.drop_duplicates("url")
    step("1. drop duplicate URLs", df)

    is_scraped = df["origin"] == "scraped"
    commerce = is_scraped & (df["section"].isin(COMMERCE_SECTIONS) | df["slug"].str.contains(COMMERCE_SLUG))
    df = df[~commerce]
    step(f"2. drop {int(commerce.sum())} scraped deals / betting / promo-code pages", df)

    is_scraped = df["origin"] == "scraped"
    incomplete = (df["n_words"] == 0) | (is_scraped & (df["n_words"] < args.min_words))
    df = df[~incomplete]
    step(f"3. drop empty headlines (and scraped ones < {args.min_words} words)", df)

    is_scraped = df["origin"] == "scraped"
    in_url_train = is_scraped & df["text"].isin(set(df.loc[~is_scraped, "text"]))
    df = df[~in_url_train]
    step("4. drop scraped rows whose headline is already in url_train", df)

    df = df.drop_duplicates(["label", "text"])
    step("5. drop duplicate headlines within an outlet", df)

    n_labels = df.groupby("text")["label"].nunique()
    conflict = set(n_labels[n_labels > 1].index)
    df = df[~df["text"].isin(conflict)]
    step(f"6. drop {len(conflict)} headlines found under both outlets", df)

    is_scraped = df["origin"] == "scraped"
    sc, ut = df[is_scraped].copy(), df[~is_scraped]
    if args.balance == "month":
        sc["month"] = sc["lastmod"].str[:7]
        per_month = sc.groupby(["month", "label"]).size().unstack(fill_value=0).min(axis=1)
        sc = pd.concat([g.sample(n=int(per_month[m]), random_state=args.seed)
                        for (m, _), g in sc.groupby(["month", "label"])]).drop(columns="month")
    elif args.balance == "global":
        n = sc["label"].value_counts().min()
        sc = sc.groupby("label", group_keys=False).sample(n=n, random_state=args.seed)
    if args.per_source:
        sc = pd.concat([g.sample(n=min(len(g), args.per_source), random_state=args.seed)
                        for _, g in sc.groupby("label")])
    df = pd.concat([ut, sc])
    step(f"7. balance scraped rows ({args.balance})" + (f", cap {args.per_source}/outlet" if args.per_source else ""), df)

    # ------------------------------------------------------------------ split
    is_scraped = df["origin"] == "scraped"
    ut_fracs = {"train": 1 - args.val_frac - args.test_frac, "val": args.val_frac, "test": args.test_frac}
    sc_fracs = {"train": 1 - args.scraped_val_frac, "val_scraped": args.scraped_val_frac}
    df["split"] = pd.concat([stratified_split(df[~is_scraped], ut_fracs, args.seed),
                             stratified_split(df[is_scraped], sc_fracs, args.seed)])
    df["label_id"] = df["label"].map(LABEL_ID)
    assert df.groupby("text")["split"].nunique().max() == 1, "a headline appears in two splits"
    assert (df["split"] != "").all()

    df = df.sort_values(["split", "origin", "label", "url"])[COLUMNS]
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "dataset_clean.csv", index=False)
    for name in ["train", "val", "test", "val_scraped"]:
        df[df["split"] == name].to_csv(outdir / f"{name}.csv", index=False)

    # ------------------------------------------------------------------ report
    r = ["Cleaning log", *("  " + line for line in log), "", "Splits (rows by label and origin)"]
    tab = df.groupby(["split", "origin", "label"]).size().unstack(fill_value=0)
    tab["total"] = tab.sum(axis=1)
    r += ["  " + line for line in tab.to_string().splitlines()]
    r += ["", "Headline statistics by origin and label"]
    words = df["text"].str.split()
    stats = pd.DataFrame({
        "rows": df.groupby(["origin", "label"]).size(),
        "avg_words": df.groupby(["origin", "label"])["n_words"].mean().round(2),
        "stopword_share": words.map(lambda ws: sum(w in STOPWORDS for w in ws) / len(ws))
                               .groupby([df["origin"], df["label"]]).mean().round(3),
    })
    r += ["  " + line for line in stats.to_string().splitlines()]
    for origin in ["url_train", "scraped"]:
        for label in [FOX, NBC]:
            sub = df[(df["origin"] == origin) & (df["label"] == label)]
            top = sub["section"].value_counts().head(8)
            r.append(f"  top sections, {origin} {label}: " + ", ".join(f"{k} {v}" for k, v in top.items()))
    dated = df[df["lastmod"] != ""]
    r.append(f"  scraped lastmod range: {dated['lastmod'].min()} to {dated['lastmod'].max()}")
    r += ["", "Random sample for manual inspection (label | text)"]
    for _, row in df.sample(12, random_state=args.seed).iterrows():
        r.append(f"  {row['label']:7} | {row['text']}")
    r += ["", "Wrote " + ", ".join(f"{n}.csv ({(df['split'] == n).sum()})" for n in ["train", "val", "test", "val_scraped"])
          + f" and dataset_clean.csv ({len(df)}) to {outdir}/"]
    report = "\n".join(r)
    (outdir / "cleaning_report.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
