"""
Build one month's paste blocks for the workbook's `shorts` sheet, from BigQuery.

Two blocks, each written only when it has rows:

  * APPEND    results/shorts/shorts_sheet_append_<month>.csv
    Whole rows, in the sheet's own column order, for the month's Shorts that are
    not in the sheet yet. **This is the normal case from 2026-11**: the weekly
    `yt-weekly` job lists the Shorts in `YouTube_data.video_metadata`, so nobody
    has to export them from Studio / the API and add them by hand first. Paste
    it below the last row of the sheet.

  * OVERWRITE results/shorts/shorts_sheet_paste_<month>.csv
    The 7 label columns for rows the sheet already has for the month (the
    pre-2026-11 flow, where the editor pasted the month's rows first). Paste it
    over those rows. A cell the pipeline cannot determine keeps the sheet's
    current value, so a hand-filled bite_reel is never blanked.

Labels (`new_category`, `confidence`, `bite_reel`) come from
`youtube_channel_summary.video_news_category`, written by the monthly
classification job. The three tag columns are computed from the weekly pull's
title / description / API tags with the same functions `build_shorts_dataset.py`
uses, so that script no longer has to run first and no `<month>_api.csv` is
needed. (2026-10 check: 70/70 `tags` identical; `desc_tags` / `yt_tags` differ
only where the old sheet cell was blank.) `data/shorts/shorts_all.csv` is still
used for any id the weekly pull does not have.

The month is the **Taipei** publish date, like the sheet's 影片發布時間. Labels
are looked up by id, not by date, so a Short published just after midnight on
the 1st (still the previous month in UTC) is not lost between the two.

Metric columns (觀看次數, 平均觀看時間 …) are left blank: they were period numbers
from the Studio-style export, only for reading, and `yt_shorts_bq.py` ignores them.

It never opens the .xlsx for writing — openpyxl strips every formula's cached
value workbook-wide (same trap as `NewCategory`).

`bite_reel` is left BLANK where nothing determined it. Blank is not FALSE: the
video layer cannot read a video that is not public — Gemini returns a flat 403 —
and recording that as a confident negative would be a lie the sheet cannot
distinguish from a real one. The commonest cause is the video being set to
Private after publication; the script says so and prints the link so the value
can be filled by hand after watching it in Studio.

Usage:
    python scripts/build_shorts_sheet_month.py --month 2026-11
    python scripts/build_shorts_sheet_month.py --month 2026-11 --out-dir somewhere/
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")]

from configs.category_mapping_v2 import to_display_label  # noqa: E402
from build_shorts_dataset import (  # noqa: E402
    description_hashtags, extract_hashtags, strip_boilerplate)
from distilbert_infer import clean_tag  # noqa: E402

XLSX = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
SHEET = "shorts"
ID_COL = "ID"
DATE_COL = "影片發布時間"
SHORTS_CSV = PROJECT_ROOT / "data" / "shorts" / "shorts_all.csv"
OUT_DIR = PROJECT_ROOT / "results" / "shorts"

# Project id from .env / the environment, not the code (the repo is public).
from dotenv import load_dotenv  # noqa: E402
load_dotenv(PROJECT_ROOT / ".env")
GCP_PROJECT = os.environ.get("GCP_PROJECT", "")
if not GCP_PROJECT:
    sys.exit("ERROR: GCP_PROJECT is not set. Put GCP_PROJECT=<project-id> in .env.")
LABEL_TABLE = f"{GCP_PROJECT}.youtube_channel_summary.video_news_category"
META_TABLE = f"{GCP_PROJECT}.YouTube_data.video_metadata"

# The sheet's 頻道 column predates the Explained -> Explains rename; keep its values.
SHEET_CHANNEL = {"news": "news", "explains": "explained"}

# Same columns, same order, as build_shorts_sheet.py — the sheet already has them.
NEW_COLS = ["new_category", "confidence", "bite_reel", "bite_reel_src",
            "tags", "desc_tags", "yt_tags"]


def month_bounds(month: str) -> tuple[str, str]:
    try:
        p = pd.Period(month, freq="M")
    except Exception:  # noqa: BLE001 — argparse hands us arbitrary strings
        sys.exit(f"ERROR: --month must look like 2026-08, got {month!r}")
    return str(p.start_time.date()), str(p.end_time.date())


def _query(sql: str, params: list, project: str) -> pd.DataFrame:
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    return client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)
                        ).result().to_dataframe()


def fetch_month_shorts(start: str, end: str, project: str) -> pd.DataFrame:
    """Newsroom Shorts published in [start, end] (Taipei), from the weekly pull."""
    from google.cloud import bigquery

    return _query(f"""
        SELECT video_id, channel_key, title, description, tags, publish_date_tpe,
               duration_sec, privacy_status
        FROM `{META_TABLE}`
        WHERE creator_content_type = 'shorts'
          AND channel_key IN ('news', 'explains')
          AND publish_date_tpe BETWEEN @start AND @end
    """, [bigquery.ScalarQueryParameter("start", "DATE", start),
          bigquery.ScalarQueryParameter("end", "DATE", end)], project)


def fetch_meta(ids: list[str], project: str) -> pd.DataFrame:
    from google.cloud import bigquery

    if not ids:
        return pd.DataFrame(columns=["video_id", "title", "description", "tags", "privacy_status"])
    return _query(f"""
        SELECT video_id, title, description, tags, privacy_status
        FROM `{META_TABLE}` WHERE video_id IN UNNEST(@ids)
    """, [bigquery.ArrayQueryParameter("ids", "STRING", ids)], project)


def fetch_labels(ids: list[str], project: str) -> pd.DataFrame:
    from google.cloud import bigquery

    if not ids:
        return pd.DataFrame(columns=["new_category", "confidence", "bite_reel", "source"])
    return _query(f"""
        SELECT video_id, new_category, confidence, bite_reel, source
        FROM `{LABEL_TABLE}` WHERE video_id IN UNNEST(@ids)
    """, [bigquery.ArrayQueryParameter("ids", "STRING", ids)], project).set_index("video_id")


def tag_columns(meta: pd.DataFrame) -> pd.DataFrame:
    """The sheet's three tag columns from the weekly pull, as build_shorts_dataset makes them."""
    def api_tags(v):
        return ", ".join(str(t) for t in v) if v is not None and len(v) else ""

    out = pd.DataFrame(index=meta["video_id"])
    out["tags"] = meta["title"].map(extract_hashtags).values
    out["desc_tags"] = meta["description"].map(description_hashtags).values
    out["yt_tags"] = meta["tags"].map(api_tags).map(strip_boilerplate).map(clean_tag).values
    return out


def label_block(ids: pd.Series, labels: pd.DataFrame, tags: pd.DataFrame,
                shorts_csv: Path) -> pd.DataFrame:
    out = pd.DataFrame({ID_COL: ids.values})
    k = ids.astype(str).str.strip()
    out["new_category"] = k.map(labels["new_category"]).map(
        lambda v: "" if pd.isna(v) else to_display_label(v)).values
    out["confidence"] = pd.to_numeric(k.map(labels["confidence"]), errors="coerce").round(4).values
    br = k.map(labels["bite_reel"])
    out["bite_reel"] = br.map({True: "TRUE", False: "FALSE"}).fillna("").values
    out["bite_reel_src"] = br.map(lambda v: "" if pd.isna(v) else "pipeline").values

    fallback = (pd.read_csv(shorts_csv).set_index("video_id") if shorts_csv.exists()
                else pd.DataFrame(columns=["tags", "desc_tags", "yt_tags"]))
    for c in ("tags", "desc_tags", "yt_tags"):
        from_bq = k.map(tags[c]) if len(tags) else pd.Series(index=k.index, dtype=object)
        from_csv = k.map(fallback[c]) if c in fallback.columns else pd.Series(index=k.index, dtype=object)
        out[c] = from_bq.where(from_bq.notna(), from_csv).fillna("").values
    return out[[ID_COL] + NEW_COLS]


def report(block: pd.DataFrame, privacy: dict[str, str], label: str) -> None:
    print(f"\n[{label}] {len(block)} row(s)")
    for c in NEW_COLS:
        n = int((block[c].astype(str).str.strip().replace("nan", "") != "").sum())
        print(f"  {c:<14}: {n}/{len(block)}")

    missing = block[block["new_category"].astype(str).str.strip() == ""]
    if len(missing):
        print(f"\n  {len(missing)} row(s) have NO label — not in {LABEL_TABLE}. "
              "Has the monthly classification run for this month?")
        for vid in missing[ID_COL]:
            print(f"    {vid}")

    undecided = block[block["bite_reel"].astype(str).str.strip() == ""]
    if len(undecided):
        print(f"\n  {len(undecided)} row(s) have bite_reel BLANK — nothing determined "
              "them (blank is NOT False). Fill these by hand:")
        for vid in undecided[ID_COL]:
            why = privacy.get(vid)
            note = (f"   [{why} — the detector cannot read it; open it in Studio]"
                    if why and str(why).lower() != "public" else "")
            print(f"    https://www.youtube.com/watch?v={vid}{note}")

    dash = [v for v in block[ID_COL] if str(v).startswith("-")]
    if dash:
        print(f"\n  {len(dash)} ID(s) start with '-' — set the ID column to Text in Excel before "
              f"pasting, or they turn into #NAME?: {dash}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, metavar="YYYY-MM")
    ap.add_argument("--xlsx", type=Path, default=XLSX)
    ap.add_argument("--sheet", default=SHEET)
    ap.add_argument("--shorts", type=Path, default=SHORTS_CSV,
                    help="build_shorts_dataset.py output; tag fallback for ids the weekly pull lacks")
    ap.add_argument("--project", default=GCP_PROJECT)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    start, end = month_bounds(args.month)

    sheet = pd.read_excel(args.xlsx, sheet_name=args.sheet)
    if ID_COL not in sheet.columns:
        sys.exit(f"ERROR: `{ID_COL}` not in sheet `{args.sheet}` (columns: {list(sheet.columns)})")
    # At least one ID in the sheet carries a leading space; unstripped it silently
    # fails to match and the row comes out blank.
    sheet["_k"] = sheet[ID_COL].astype(str).str.strip()
    dates = pd.to_datetime(sheet[DATE_COL], errors="coerce")
    existing = sheet[(dates >= start) & (dates <= end)]

    month_meta = fetch_month_shorts(start, end, args.project)
    print(f"Weekly pull: {len(month_meta)} Newsroom Short(s) published {start}..{end} (Taipei)")
    new_meta = month_meta[~month_meta["video_id"].isin(set(sheet["_k"]))].copy()
    if month_meta.empty and existing.empty:
        sys.exit(f"ERROR: no Shorts for {args.month} in {META_TABLE} or in the sheet. "
                 "Has yt-weekly run since the month ended?")

    ids = sorted(set(existing["_k"]) | set(new_meta["video_id"]))
    labels = fetch_labels(ids, args.project)
    meta = pd.concat([new_meta, fetch_meta(sorted(set(existing["_k"]) - set(new_meta["video_id"])),
                                           args.project)], ignore_index=True)
    tags = tag_columns(meta) if len(meta) else pd.DataFrame(columns=["tags", "desc_tags", "yt_tags"])
    privacy = dict(zip(meta["video_id"], meta["privacy_status"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if len(new_meta):
        new_meta["_order"] = new_meta["channel_key"].map({"news": 0, "explains": 1})
        new_meta = new_meta.sort_values(["_order", "publish_date_tpe", "video_id"])
        labels_block = label_block(new_meta["video_id"], labels, tags, args.shorts)
        full = pd.DataFrame("", index=range(len(new_meta)),
                            columns=[c for c in sheet.columns if c != "_k"])
        full["頻道"] = new_meta["channel_key"].map(SHEET_CHANNEL).values
        full[ID_COL] = new_meta["video_id"].values
        full["影片標題"] = new_meta["title"].values
        full[DATE_COL] = pd.to_datetime(new_meta["publish_date_tpe"]).dt.strftime("%Y-%m-%d").values
        full["時間長度"] = new_meta["duration_sec"].values
        full["Type"] = "Shorts"
        for c in NEW_COLS:
            full[c] = labels_block[c].values
        path = args.out_dir / f"shorts_sheet_append_{args.month}.csv"
        # utf-8-sig: without the BOM Excel on a zh-TW system reads UTF-8 as cp950.
        full.to_csv(path, index=False, encoding="utf-8-sig")
        report(labels_block, privacy, "APPEND")
        first = len(sheet) + 2   # header + 1-based
        print(f"\nSaved: {path}")
        print(f"Paste it (without the header row) at Excel row {first} of the `{args.sheet}` sheet, "
              f"below the last row. Columns are already in the sheet's order.")

    if len(existing):
        first, last = existing.index.min() + 2, existing.index.max() + 2
        contiguous = list(existing.index) == list(range(existing.index.min(), existing.index.max() + 1))
        block = label_block(existing["_k"], labels, tags, args.shorts)
        block[ID_COL] = existing[ID_COL].values
        # Never blank a cell the sheet already fills. Blank here only means
        # "nothing determined it" — e.g. bite_reel for a Private Short the
        # detector cannot read, which the editor then filled by hand
        # (bite_reel_src = human_verdict). 2026-11-10: pasting the 2026-09 block
        # as generated would have erased jGl-yhzSIsI's hand verdict.
        kept = 0
        for c in NEW_COLS:
            if c not in existing.columns:
                continue
            old = existing[c].map(lambda v: "" if pd.isna(v) else
                                  ("TRUE" if v is True else "FALSE" if v is False else str(v)))
            keep = (block[c].astype(str).str.strip().replace("nan", "") == "").values \
                & (old.str.strip() != "").values
            block.loc[keep, c] = old.values[keep]
            kept += int(keep.sum())
        if kept:
            print(f"\n  kept {kept} cell(s) from the sheet where nothing new was determined "
                  "(a hand-filled value is never blanked)")
        path = args.out_dir / f"shorts_sheet_paste_{args.month}.csv"
        block.to_csv(path, index=False, encoding="utf-8-sig")
        report(block, privacy, "OVERWRITE")
        print(f"\nSaved: {path}")
        print(f"Paste columns {NEW_COLS[0]}..{NEW_COLS[-1]} into Excel rows {first}-{last} "
              "of the `shorts` sheet (overwrite, do not insert)."
              + ("" if contiguous else "  The month's rows are NOT contiguous — paste row by row, "
                 "or sort the sheet by date first."))

    stray = set(existing["_k"]) - set(month_meta["video_id"])
    if len(month_meta) and stray:
        print(f"\nNOTE: {len(stray)} sheet row(s) for {args.month} are not Shorts in the weekly pull "
              f"(Private, deleted, or a different month in Taipei time): {sorted(stray)}")


if __name__ == "__main__":
    main()
