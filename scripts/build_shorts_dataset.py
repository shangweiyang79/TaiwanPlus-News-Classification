"""
Build the Shorts (vertical video) dataset for classification experiments.

Why this exists
---------------
`update_excel_newcategory.py` filters on `type == "video"`, so all 450 Shorts
rows have never been classified. They are also the hardest rows we have:

    Tag                 non-empty in    7 / 450   ← DistilBERT's 2nd input is gone
    ContentCategoryName non-empty in    0 / 450   ← no ground truth at all
    Description         non-empty in   86 / 450   (main-sheet VOD-ID XLOOKUP)
    title hashtags      present in     97 / 450   (#china #taiwan …)

This script rebuilds whatever signal is recoverable from the workbook:

  1. hashtags scraped out of the title  → a free stand-in for the missing Tag
  2. Description via TWO join paths     → 86 (VOD ID) + ~48 (normalised title
     match against the `CMS Vod Export` sheet) = ~134 / 450

and emits three ready-to-score text columns (`text_title`, `text_hash`,
`text_desc`) so the downstream variant comparison never has to touch the
inference code's preprocessing.

Note on the `youtube API` *sheet*: it has a 影片描述 (video description) column and
covers 436/450 Shorts, but the column is empty for every one of its 10,185 rows,
so it is not a usable description source. ~134/450 is the workbook's ceiling.

`--yt-export` lifts that ceiling
--------------------------------
A YouTube Data API pull (`data/2026*_youtube.csv`, Chinese headers)
carries 影片描述 for 100% of its rows and 標籤 for ~92% — and the 標籤 field is the
*same data* as the workbook's `Tag`, merely comma-separated instead of JSON
(measured: 1799 overlapping rows, 83.4% exact set match, identical vocabulary).
Passing one or more such exports via `--yt-export` recovers, for 2026 Shorts,
96/123 tags and 123/123 descriptions — versus 7/450 and 148/450 from the workbook.

That matters because `clean_tag` turns `"AI, Beijing, TSMC"` into `"AI Beijing
TSMC"`, which is exactly the shape DistilBERT was trained on. The premise behind
"Shorts must use pure Gemini" was that Tag is empty on 443/450 rows, leaving
DistilBERT out-of-distribution. Where an export exists, that premise no longer
holds and the choice has to be re-measured rather than inherited.

The export therefore feeds *new* columns (`yt_tags`, `yt_desc`, `text_tag`,
`text_full`) and never mutates `text_title` / `text_hash` / `text_desc`. Those
three are what the 159-row gold set was scored on; silently changing them would
destroy the only baseline the new variants can be compared against.

Usage:
    python scripts/build_shorts_dataset.py             # writes data/shorts/shorts_all.csv
    python scripts/build_shorts_dataset.py --dry-run   # stats only, no files written
    python scripts/build_shorts_dataset.py --yt-export data/20260101_20260731_youtube.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from distilbert_infer import clean_tag, clean_title  # noqa: E402  — exact training-time cleaning

XLSX = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
MAIN_SHEET = "video_report_TaiwanPlusNews_V_v"
CMS_SHEET = "CMS Vod Export"
SHORTS_SHEET = "shorts"  # the editor's own list; gets new rows before `type` is filled
OUT_DIR = PROJECT_ROOT / "data" / "shorts"

DESC_LEAD_CHARS = 300  # DistilBERT's MAX_LEN is 256 tokens and it only ever saw
                       # "title + short keywords" in training — a 1000-char blob
                       # is *more* out-of-distribution, not less.

KEEP_COLS = [
    "video_id", "time_published", "video_title", "title_clean", "hashtags",
    "tags", "tag_source", "description", "desc_lead", "description_source",
    "text_title", "text_hash", "text_desc",
    # --- from --yt-export; empty when no export covers the row ---
    "yt_tags", "desc_tags", "yt_desc", "yt_desc_lead", "text_tag", "text_full", "yt_source",
    "video_length", "views", "video_url", "VOD ID", "program",
]

# Headers of the operator's YouTube Data API pull (zh-TW), which is where 標籤
# and 影片描述 come from — Studio cannot export either field.
YT_COLS = {
    "video_id": "影片ID",
    "title": "影片標題",
    "tags": "標籤",
    "description": "影片描述",
}

# A title that survives clean_title() with fewer than this many characters is a
# broken row, not a short headline: the suffix stripped away and nothing was left.
MIN_TITLE_CHARS = 6

# Channel boilerplate applied to ~229 videos as one block, carrying zero class
# signal — it is SEO furniture, not topic. The workbook's curated `Tag` never
# contained these, so leaving them in feeds DistilBERT tokens it never saw in
# training on *every* row, which is the opposite of the point of using real tags.
BOILERPLATE_TAGS = {
    "news", "global news", "taiwan news", "taiwanplus", "taiwan+",
    "taiwanplus news", "taiwan plus",
}


def _is_boilerplate(tag: str) -> bool:
    """Match with and without spaces: `#TaiwanPlusNews` == `TaiwanPlus News`."""
    t = tag.strip().lower()
    return t in BOILERPLATE_TAGS or t.replace(" ", "") in {
        b.replace(" ", "") for b in BOILERPLATE_TAGS}


def strip_boilerplate(tags: str) -> str:
    """Drop channel-level SEO tags, keep topical ones. Input is a comma-separated field."""
    if not tags or pd.isna(tags):
        return ""
    kept = [t.strip() for t in str(tags).split(",") if t.strip() and not _is_boilerplate(t)]
    return ", ".join(kept)


def description_hashtags(description) -> str:
    """
    Hashtags from the FULL description body — a signal `desc_lead` throws away.

    Editors write a topical hashtag block (`#NVIDIA #JensenHuang #GTC #AI`) at the
    *end* of the description, after the copy and the reporter credit. Descriptions
    average ~1160 chars while `lead()` keeps the first ~300, so every one of those
    tags was being truncated off: 137 of 139 export-covered Shorts have them.

    They are also better than the 標籤 field, which is largely channel SEO
    furniture — these name the actual entities (KMT, earthquake, LaiChingte).
    Boilerplate (#TaiwanPlusNews, #Taiwan) is dropped by the same rule as 標籤.
    """
    if pd.isna(description):
        return ""
    tags = [t for t in _HASHTAG_RE.findall(str(description)) if not _is_boilerplate(t)]
    seen, out = set(), []
    for t in tags:  # preserve editor order, drop repeats
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return " ".join(out)

_HASHTAG_RE = re.compile(r"#(\w+)")


def extract_hashtags(title) -> str:
    """`... #china #russia` -> `china russia` (mirrors the space-joined Tag shape)."""
    if pd.isna(title):
        return ""
    return " ".join(_HASHTAG_RE.findall(str(title)))


def strip_hashtags(title) -> str:
    if pd.isna(title):
        return ""
    return _HASHTAG_RE.sub(" ", str(title))


def title_only(title) -> str:
    """TaiwanPlus suffix + hashtags removed, whitespace collapsed."""
    return re.sub(r"\s+", " ", clean_title(strip_hashtags(title))).strip()


def norm_key(text) -> str:
    """Join key: lowercase, hashtags/suffix/punctuation stripped to bare words."""
    if pd.isna(text):
        return ""
    t = str(text).lower()
    t = _HASHTAG_RE.sub(" ", t)
    t = re.sub(r"[｜|]\s*taiwanplus news", " ", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return t.strip()


def lead(description, max_chars: int = DESC_LEAD_CHARS) -> str:
    """First ~2 sentences of the description, hard-capped at max_chars."""
    if pd.isna(description) or not str(description).strip():
        return ""
    text = re.sub(r"\s+", " ", str(description)).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = " ".join(sentences[:2]).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0]
    return out


def load_shorts(xlsx: Path, sheet: str) -> pd.DataFrame:
    """
    Shorts membership from TWO sources, unioned.

    The main sheet's `type` column is filled by hand and always lags: the newest
    rows sit at NaN for weeks, so `type == "Shorts"` silently drops the very
    months a monthly job exists to process (July 2026: 16 Shorts, all present in
    the main sheet, all with `type` empty).

    The `shorts` sheet is the editor's own list and gets the new rows first, so
    its `ID` column is used as a second membership source. Nothing is guessed —
    a row must be named as a Short by one sheet or the other.

    (Duration cannot substitute: 1704 of 2574 ordinary 2026 videos are <=181s,
    completely overlapping the Shorts length range.)
    """
    print(f"Loading {xlsx.name} :: {sheet} ...")
    df = pd.read_excel(xlsx, sheet_name=sheet)
    df["_vid"] = df["video_id"].astype(str).str.strip()

    by_type = df["type"] == "Shorts"
    ids = shorts_sheet_ids(xlsx)
    by_sheet = df["_vid"].isin(ids)

    shorts = df[by_type | by_sheet].copy()
    shorts["time_published"] = pd.to_datetime(shorts["time_published"], errors="coerce")
    extra = int((by_sheet & ~by_type).sum())
    print(f"  {len(df)} rows total -> {len(shorts)} Shorts "
          f"({int(by_type.sum())} via type column"
          + (f" + {extra} recovered from the `shorts` sheet" if extra else "") + ")")
    if extra:
        missing = shorts.loc[by_sheet & ~by_type, "time_published"]
        print(f"    recovered rows span {missing.min():%Y-%m-%d} .. {missing.max():%Y-%m-%d}"
              " — main-sheet `type` not yet filled for these")
    return shorts.drop(columns="_vid").sort_values("time_published").reset_index(drop=True)


def shorts_sheet_ids(xlsx: Path) -> set[str]:
    """`shorts` sheet ID column. One ID carries a leading space — strip or the join dies."""
    try:
        sheet = pd.read_excel(xlsx, sheet_name=SHORTS_SHEET, usecols=["ID"])
    except ValueError:
        print(f"  (no `{SHORTS_SHEET}` sheet — falling back to the type column alone)")
        return set()
    return set(sheet["ID"].dropna().astype(str).str.strip()) - {""}


def attach_descriptions(shorts: pd.DataFrame, xlsx: Path) -> pd.DataFrame:
    """
    Two-path description join.

    Path 1: the main sheet's own `Description` column (an XLOOKUP on VOD ID whose
            cached value pandas reads) — 86 rows.
    Path 2: for rows path 1 missed, match a normalised title against the
            `CMS Vod Export` sheet — recovers ~48 more where the VOD ID link is
            absent but the same story exists in the CMS export.
    """
    shorts = shorts.copy()
    shorts["description"] = shorts["Description"].where(
        shorts["Description"].notna() & (shorts["Description"].astype(str).str.strip() != "")
    )
    shorts["description_source"] = shorts["description"].notna().map({True: "vod_id", False: "none"})

    print(f"Loading {xlsx.name} :: {CMS_SHEET} for the title-match fallback ...")
    cms = pd.read_excel(xlsx, sheet_name=CMS_SHEET, usecols=["Title", "Description"])
    cms = cms[cms["Description"].notna() & (cms["Description"].astype(str).str.strip() != "")]
    cms["_k"] = cms["Title"].map(norm_key)
    cms = cms[cms["_k"] != ""].drop_duplicates("_k")
    lookup = dict(zip(cms["_k"], cms["Description"]))

    missing = shorts["description"].isna()
    keys = shorts.loc[missing, "video_title"].map(norm_key)
    hits = keys.map(lookup)
    shorts.loc[missing, "description"] = hits
    shorts.loc[missing & hits.notna(), "description_source"] = "title_match"

    return shorts


# Where monthly API exports accumulate. The set of exports IS an input to this
# script — it rebuilds the whole file every run and the tag columns come only
# from the exports handed to it, so naming them by hand means the list grows by
# one every month and forgetting last month's silently blanks that month.
EXPORT_DIRS = [PROJECT_ROOT / "data" / "api_exports", PROJECT_ROOT / "data", PROJECT_ROOT]
EXPORT_GLOBS = ["*_api.csv", "*_youtube.csv"]


def has_yt_columns(path: Path) -> bool:
    """Cheap header check — `data/` also holds older pulls in a different shape."""
    try:
        head = pd.read_csv(path, encoding="utf-8-sig", nrows=0)
    except Exception:  # noqa: BLE001 — an unreadable file is simply not an export
        return False
    return all(c in head.columns for c in YT_COLS.values())


def discover_yt_exports() -> list[Path]:
    """
    Every API export on disk, so the monthly command needs no filenames.

    Scans ALL of EXPORT_DIRS and unions the result — an earlier version returned
    the first directory that matched, which found the Jan-Jul pull in `data/` and
    never looked in the project root, silently blanking the month whose export
    was sitting there. Same-named files resolve to the earliest directory.

    Files without the zh-TW export columns are skipped rather than fatal:
    `data/youtube_news_2407-2510.csv` is an older pull in a different shape and
    would otherwise abort the run.

    Sorted by name, and `load_yt_exports` lets later files win on a duplicate
    video_id, so re-exporting a month just replaces it.
    """
    by_name: dict[str, Path] = {}
    for d in EXPORT_DIRS:
        if not d.is_dir():
            continue
        for f in sorted({f for g in EXPORT_GLOBS for f in d.glob(g)}):
            if f.name in by_name:
                continue
            if has_yt_columns(f):
                by_name[f.name] = f
            else:
                print(f"  skipping {f.name} (not a Data API pull)")
    return [by_name[n] for n in sorted(by_name)]



def load_yt_exports(paths: list[Path]) -> pd.DataFrame:
    """
    Concatenate YouTube Data API pulls into video_id -> (tags, description).

    Later files win on duplicate video_id, so overlapping date ranges resolve to
    the most recently exported copy (tags get edited on YouTube after publish).
    """
    frames = []
    for path in paths:
        if not path.exists():
            sys.exit(f"ERROR: --yt-export file not found: {path}")
        # utf-8-sig: the pull is written with a BOM.
        df = pd.read_csv(path, encoding="utf-8-sig")
        missing = [c for c in YT_COLS.values() if c not in df.columns]
        if missing:
            sys.exit(f"ERROR: {path.name} is not a YouTube Data API pull — "
                     f"missing column(s): {', '.join(missing)}")
        df = df[list(YT_COLS.values())].rename(
            columns={v: k for k, v in YT_COLS.items()})
        df["_src"] = path.name
        frames.append(df)
        print(f"  {path.name}: {len(df)} rows, "
              f"tags {df['tags'].notna().sum()}, desc {df['description'].notna().sum()}")

    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates("video_id", keep="last").set_index("video_id")


def attach_yt_export(shorts: pd.DataFrame, yt: pd.DataFrame) -> pd.DataFrame:
    """
    Add the export's tags/description as NEW columns.

    Deliberately additive: `description` / `desc_lead` / `text_*` from the
    workbook path are left exactly as they were, so an eval run before and after
    this join is comparing variants rather than comparing two different datasets.
    """
    out = shorts.copy()

    # Repair degenerate titles before anything downstream reads them. The main
    # sheet is hand-maintained and a row can lose its headline, leaving only the
    # `｜TaiwanPlus News` suffix — which clean_title() then strips to "". The
    # classifier receives an empty string and Gemini returns a coin-flip label at
    # confidence 0 (observed: _1BVogQia-Q, a 228 Incident short, labelled
    # Politics). The export always carries the real title, so prefer it whenever
    # the workbook's is unusable. Rare (1/15724) but silent, and nobody is
    # watching a scheduled monthly run.
    if "title" in yt.columns:
        cleaned = out["video_title"].map(
            lambda t: re.sub(r"\s+", " ", clean_title(t)).strip())
        broken = cleaned.str.len() < MIN_TITLE_CHARS
        rescue = out["video_id"].map(yt["title"])
        fixed = broken & rescue.notna()
        if fixed.any():
            out.loc[fixed, "video_title"] = rescue[fixed]
            print(f"  repaired {int(fixed.sum())} degenerate title(s) from the export:")
            for vid, new in zip(out.loc[fixed, "video_id"], rescue[fixed]):
                print(f"    {vid}: -> {new[:70]}")
        if (broken & ~fixed).any():
            print(f"  WARNING: {int((broken & ~fixed).sum())} row(s) still have an "
                  "unusable title and no export to repair them from")

    joined = out["video_id"].map(yt["tags"]) if len(yt) else pd.Series(index=out.index, dtype=object)
    out["yt_tags"] = joined.map(strip_boilerplate).map(clean_tag).fillna("")
    out["yt_desc"] = (out["video_id"].map(yt["description"])
                      if len(yt) else pd.Series(index=out.index, dtype=object))
    out["yt_source"] = (out["video_id"].map(yt["_src"])
                        if len(yt) else pd.Series(index=out.index, dtype=object)).fillna("")

    # Description for the richer variants: prefer the export (fresher, 100%
    # coverage where it reaches), fall back to whatever the workbook recovered.
    desc = out["yt_desc"].where(out["yt_desc"].notna(), out["description"])
    out["yt_desc_lead"] = desc.map(lead)
    out["desc_tags"] = desc.map(description_hashtags)
    return out


def build(shorts: pd.DataFrame) -> pd.DataFrame:
    out = shorts.copy()
    out["hashtags"] = out["video_title"].map(extract_hashtags)
    out["title_clean"] = out["video_title"].map(title_only)
    out["desc_lead"] = out["description"].map(lead)

    # A single reportable `tags` column from the two disjoint sources: hashtags
    # scraped from the title (97 rows) and the workbook's own `Tag` (7 rows, JSON
    # like ["Takaichi Sanae"] — clean_tag strips the brackets/quotes). They never
    # co-occur, so first-non-empty wins and `tag_source` records which it was.
    # NOTE: kept separate from `hashtags`, which feeds text_hash / text_desc —
    # changing those would change what the model was scored on.
    wb_tag = (out["Tag"].map(clean_tag) if "Tag" in out.columns
              else pd.Series("", index=out.index))
    out["tags"] = out["hashtags"].where(out["hashtags"].str.strip() != "", wb_tag)
    out["tag_source"] = ""
    out.loc[out["hashtags"].str.strip() != "", "tag_source"] = "title_hashtags"
    out.loc[(out["hashtags"].str.strip() == "") & (wb_tag.str.strip() != ""),
            "tag_source"] = "workbook_tag"

    def join(*parts: str) -> str:
        return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()

    out["text_title"] = out["title_clean"]
    out["text_hash"] = [join(t, h) for t, h in zip(out["title_clean"], out["hashtags"])]
    out["text_desc"] = [join(t, h, d) for t, h, d
                        in zip(out["title_clean"], out["hashtags"], out["desc_lead"])]

    # --- variants that exist only where --yt-export covers the row ---
    # `text_tag` is the one that matters: title + real Tag is byte-for-byte the
    # recipe DistilBERT trained on, so it is the first Shorts input that isn't
    # out-of-distribution. `text_full` adds the description lead on top.
    for col in ("yt_tags", "yt_desc_lead", "desc_tags"):
        if col not in out.columns:
            out[col] = ""
    for col in ("yt_desc", "yt_source"):
        if col not in out.columns:
            out[col] = pd.NA
    yt_tags = out["yt_tags"].fillna("")
    yt_lead = out["yt_desc_lead"].fillna("")
    d_tags = out["desc_tags"].fillna("")
    out["text_tag"] = [join(t, g, h) for t, g, h
                       in zip(out["title_clean"], yt_tags, d_tags)]
    out["text_full"] = [join(t, g, h, d) for t, g, h, d
                        in zip(out["title_clean"], yt_tags, d_tags, yt_lead)]
    return out


def report(df: pd.DataFrame) -> None:
    n = len(df)
    print("\n" + "=" * 64)
    print(f"SHORTS DATASET — {n} rows  "
          f"({df['time_published'].min():%Y-%m} .. {df['time_published'].max():%Y-%m})")
    print("=" * 64)
    n_hash = (df["hashtags"].str.strip() != "").sum()
    n_tags = (df["tags"].fillna("").str.strip() != "").sum()
    src = df["description_source"].value_counts()
    n_desc = n - src.get("none", 0)
    print(f"  hashtags in title : {n_hash:3d} / {n}")
    ts = df["tag_source"].value_counts()
    print(f"  tags (any source) : {n_tags:3d} / {n}"
          f"   (title_hashtags {ts.get('title_hashtags', 0)} + "
          f"workbook_tag {ts.get('workbook_tag', 0)})")
    print(f"  description       : {n_desc:3d} / {n}"
          f"   (vod_id {src.get('vod_id', 0)} + title_match {src.get('title_match', 0)})")
    print(f"  Tag non-empty     : {df['Tag'].notna().sum():3d} / {n}   (why we need the above)")
    print("\n  description coverage by month:")
    m = df.groupby(df["time_published"].dt.to_period("M")).agg(
        n=("video_id", "size"),
        desc=("description", lambda s: s.notna().sum()),
        hashtag=("hashtags", lambda s: (s.str.strip() != "").sum()),
    )
    print(m.to_string().replace("\n", "\n  "))
    print("\n  mean text length (chars): "
          f"title {df['text_title'].str.len().mean():.0f} | "
          f"+hash {df['text_hash'].str.len().mean():.0f} | "
          f"+desc {df['text_desc'].str.len().mean():.0f}")

    covered = df["yt_source"].fillna("").str.strip() != ""
    if not covered.any():
        print("\n  (no --yt-export given: yt_tags/text_tag/text_full are empty)")
        return
    sub = df[covered]
    n_yt_tag = (sub["yt_tags"].fillna("").str.strip() != "").sum()
    print(f"\n  --- YouTube export ({covered.sum()} / {n} Shorts covered) ---")
    print(f"  yt_tags non-empty : {n_yt_tag:3d} / {covered.sum()}"
          f"   (workbook Tag gave {df['Tag'].notna().sum()} on all {n})")
    print(f"  yt_desc non-empty : {sub['yt_desc'].notna().sum():3d} / {covered.sum()}")
    print("  mean text length (chars): "
          f"+tag {sub['text_tag'].str.len().mean():.0f} | "
          f"+full {sub['text_full'].str.len().mean():.0f}")
    cov = df.groupby(df["time_published"].dt.to_period("M")).agg(
        n=("video_id", "size"),
        yt_tag=("yt_tags", lambda s: (s.fillna("").str.strip() != "").sum()),
        yt_desc=("yt_desc", lambda s: s.notna().sum()),
    )
    print("\n  YouTube-export coverage by month (tail):")
    print(cov.tail(9).to_string().replace("\n", "\n  "))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--xlsx", type=Path, default=XLSX)
    p.add_argument("--sheet", default=MAIN_SHEET)
    p.add_argument("--out", type=Path, default=OUT_DIR / "shorts_all.csv")
    p.add_argument("--dry-run", action="store_true", help="print stats, write nothing")
    p.add_argument("--yt-export", type=Path, nargs="*", default=[],
                   metavar="CSV",
                   help="YouTube Data API pull(s) supplying real tags + "
                        "descriptions. Omit to use every export found on disk "
                        "(data/api_exports/, else data/ and the project root).")
    p.add_argument("--no-discover", action="store_true",
                   help="do not auto-discover exports; use only --yt-export")
    args = p.parse_args()

    if not args.xlsx.exists():
        sys.exit(f"ERROR: workbook not found: {args.xlsx}")

    shorts = load_shorts(args.xlsx, args.sheet)
    shorts = attach_descriptions(shorts, args.xlsx)
    exports = list(args.yt_export)
    if not args.no_discover:
        # Explicit files go last so they win on a duplicate video_id.
        exports = [f for f in discover_yt_exports() if f not in exports] + exports
    if exports:
        print(f"Loading {len(exports)} YouTube export(s) ...")
        shorts = attach_yt_export(shorts, load_yt_exports(exports))
    out = build(shorts)
    report(out)

    if args.dry_run:
        print("\n(dry run — nothing written)")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[KEEP_COLS].to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.out}  ({len(out)} rows, {len(KEEP_COLS)} cols)")


if __name__ == "__main__":
    main()
