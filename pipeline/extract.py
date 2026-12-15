"""
Stage 1 — Extract: pull a month of videos from BigQuery and attach the text
fields BigQuery does not carry.

The source table is metrics-only: it has titles and view counts but no `Tag`,
no `Description`, no `type` and no `program`. Tags and descriptions come from the
**YouTube Data API**: from v13 the weekly `yt-weekly` job keeps them in
`YouTube_data.video_metadata` (`--from-bq`, see bq_inputs.py); before that the
operator pulled them monthly into a CSV (`--yt-export` / `--input-prefix`, still
supported). `type` and `program` are reconstructed in `enrich.py`.

It has to be the API, not a Studio export: **Studio cannot export 標籤 or
影片描述 at all.**

Why those two fields are worth the extra step: the API's 標籤 is the same data as
the workbook's curated `Tag` (measured on 1799 overlapping rows — 83.4% exact set
match, identical vocabulary), so it feeds DistilBERT the input shape it was
trained on, and 影片描述 comes back for ~100% of rows where the workbook managed
148/450.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from . import config as C

# The API pull is written out with zh-TW headers and a UTF-8 BOM, so the Chinese
# names are what the join matches on.
YT_COLS = {
    "video_id": "影片ID",
    "yt_title": "影片標題",
    "yt_tags": "標籤",
    "yt_description": "影片描述",
}

BQ_COLUMNS = [
    "video_id", "video_title", "video_url", "time_published",
    "video_length", "total_views", "channel_display_name",
]


def month_bounds(month: str) -> tuple[str, str]:
    """'2026-07' -> ('2026-07-01', '2026-08-01'), the half-open range BQ filters on."""
    try:
        start = pd.Period(month, freq="M")
    except Exception:  # noqa: BLE001 — argparse gives us arbitrary strings
        sys.exit(f"ERROR: --month must look like 2026-07, got {month!r}")
    return str(start.start_time.date()), str((start + 1).start_time.date())


def fetch_bigquery(month: str, *, project: str | None = None) -> pd.DataFrame:
    """
    One month of videos from the channels in `SHORTS_CHANNELS`. Livestream is
    excluded here. Explained rows are fetched, but they are only kept if they turn
    out to be Shorts (`enrich.scope_to_channels`): the Shorts list is not known
    until enrich runs.
    """
    start, end = month_bounds(month)
    if start < C.SOURCE_TABLE_START:
        sys.exit(f"ERROR: {month} predates the source table "
                 f"(starts {C.SOURCE_TABLE_START}). Earlier months exist only "
                 "in the workbook — use scripts/update_excel_newcategory.py.")

    from google.cloud import bigquery

    client = bigquery.Client(project=project or C.GCP_PROJECT)
    query = f"""
        SELECT {', '.join(BQ_COLUMNS)}
        FROM `{C.source_ref()}`
        WHERE channel_display_name IN UNNEST(@channels)
          AND time_published >= TIMESTAMP(@start)
          AND time_published <  TIMESTAMP(@end)
        ORDER BY time_published
    """
    job = client.query(query, job_config=bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("channels", "STRING", list(C.SHORTS_CHANNELS)),
            bigquery.ScalarQueryParameter("start", "STRING", start),
            bigquery.ScalarQueryParameter("end", "STRING", end),
        ]))
    df = job.result().to_dataframe()
    per_channel = ", ".join(f"{k}={v}" for k, v in
                            df["channel_display_name"].value_counts().items())
    print(f"  BigQuery: {len(df)} rows from {C.SOURCE_TABLE} "
          f"[{start} .. {end}) ({per_channel or 'none'})")
    if df.empty:
        print("  (nothing to do — the table may not have caught up with this month yet)")
    return df


def load_yt_exports(paths: list[Path]) -> pd.DataFrame:
    """API pull(s) -> video_id-indexed title/tags/description. Later files win."""
    frames = []
    for path in paths:
        if not path.exists():
            sys.exit(f"ERROR: --yt-export not found: {path}")
        df = pd.read_csv(path, encoding="utf-8-sig")
        missing = [c for c in YT_COLS.values() if c not in df.columns]
        if missing:
            sys.exit(f"ERROR: {path.name} is not a YouTube Data API pull — "
                     f"missing column(s): {', '.join(missing)}")
        df = df[list(YT_COLS.values())].rename(columns={v: k for k, v in YT_COLS.items()})
        frames.append(df)
        print(f"  api pull {path.name}: {len(df)} rows "
              f"(tags {df['yt_tags'].notna().sum()}, desc {df['yt_description'].notna().sum()})")
    if not frames:
        return pd.DataFrame(columns=list(YT_COLS)).set_index("video_id")
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates("video_id", keep="last").set_index("video_id")


def attach_text(df: pd.DataFrame, yt: pd.DataFrame) -> pd.DataFrame:
    """
    Join the export onto the BigQuery rows and repair unusable titles.

    A hand-maintained title can lose its headline and keep only the
    `｜TaiwanPlus News` suffix, which cleans down to an empty string; the
    classifier then labels an empty input (observed: _1BVogQia-Q came back
    Politics at confidence 0). The export always carries the real title, so it
    wins wherever the table's is unusable. Rare — 1 in 15,724 — but silent, and
    a scheduled run has nobody watching it.
    """
    out = df.copy()
    for col in ("yt_title", "yt_tags", "yt_description"):
        out[col] = out["video_id"].map(yt[col]) if len(yt) else pd.NA

    from distilbert_infer import clean_title  # path set up in config

    cleaned = out["video_title"].map(lambda t: str(clean_title(t)).strip())
    broken = cleaned.str.len() < 6
    fixed = broken & out["yt_title"].notna()
    if fixed.any():
        out.loc[fixed, "video_title"] = out.loc[fixed, "yt_title"]
        print(f"  repaired {int(fixed.sum())} unusable title(s) from the export")
    if (broken & ~fixed).any():
        print(f"  WARNING: {int((broken & ~fixed).sum())} row(s) have an unusable "
              "title and no export coverage — they will classify on empty text")

    covered = out["yt_description"].notna().sum()
    print(f"  export coverage: {covered}/{len(out)} descriptions, "
          f"{out['yt_tags'].notna().sum()}/{len(out)} tags")
    if len(out) and covered == 0:
        print("  WARNING: the export covers none of this month — is it the right file?")
    return out


def run(month: str, yt_exports: list[Path], *, project: str | None = None,
        text_from_bq: bool = False) -> pd.DataFrame:
    print(f"[1/4] EXTRACT  {month}")
    df = fetch_bigquery(month, project=project)
    if df.empty:
        return df
    if text_from_bq:
        from . import bq_inputs
        yt = bq_inputs.fetch_text(df["video_id"], project=project)
        bq_inputs.check_coverage(df, yt)
    else:
        yt = load_yt_exports(yt_exports)
    return attach_text(df, yt)
