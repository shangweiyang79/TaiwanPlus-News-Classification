"""
Monthly inputs from BigQuery (`--from-bq`, image v13+), replacing the two CSVs
the operator used to build and upload to GCS by the 5th.

Both come from `YouTube_data.video_metadata`, which the `yt-weekly` Cloud Run Job
(news_youtube_scrape/cloudrun_yt_weekly) MERGEs every Monday and on the 4th:

  * **text** — title / tags / description per video, the same Data API fields
    `<month>_api.csv` carried (verified on 2026-10: 491/491 rows identical);
  * **the Shorts list** — `creator_content_type = 'shorts'`, from the Analytics
    API's creatorContentType. This is what made Studio unnecessary: the old
    docstrings saying "only Studio can filter Shorts" predate it. 2026-10: the
    70 Shorts it finds are exactly the Studio/API export and `yt_shorts`.

`yt_shorts` (the workbook list, history back to 2024 and the occasional Private
video the API cannot see) is unioned in, so nothing that was a Short before can
stop being one.

A cumulative table never "goes missing" the way a CSV does, so the old guard
(no list -> stop) would never fire. `assert_fresh` replaces it: a stalled weekly
feed must fail the run loudly rather than route new Shorts down the horizontal
cascade.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import config as C
from .extract import month_bounds

# The scheduled run is on the 5th; `yt-weekly` runs on the 4th (10:00 Taipei) so
# the list covers the month's last days. Requiring a pull at least this long after
# the month closes (UTC, the same boundary extract.fetch_bigquery uses) proves it.
FRESH_AFTER_MONTH_END = timedelta(days=3)
# Share of the month's BigQuery rows that must have text. Misses are videos the
# CMS account cannot see (set Private after publishing) — single digits a month.
MIN_TEXT_COVERAGE = 0.95


def _client(project: str | None):
    from google.cloud import bigquery
    return bigquery.Client(project=project or C.GCP_PROJECT)


def required_pull_after(month: str) -> datetime:
    """UTC instant the latest pull must be at or after for `month` to be covered."""
    _, end = month_bounds(month)          # first day of the next month
    return datetime.fromisoformat(end).replace(tzinfo=timezone.utc) + FRESH_AFTER_MONTH_END


def assert_fresh(month: str, *, project: str | None = None, last_seen=None) -> None:
    """Exit unless `yt-weekly` has pulled after the month closed. `last_seen` is for tests."""
    if last_seen is None:
        row = next(iter(_client(project).query(
            f"SELECT MAX(last_seen_at) AS t FROM `{C.YT_METADATA_TABLE}`").result()))
        last_seen = row.t
    need = required_pull_after(month)
    print(f"  weekly pull: last {last_seen} (need >= {need:%Y-%m-%d %H:%M} UTC for {month})")
    if last_seen is None or last_seen < need:
        sys.exit(f"ERROR: {C.YT_METADATA_TABLE} was last refreshed {last_seen}, before {month} "
                 "was fully covered. Nothing was written.\n"
                 "       Run the weekly job first, then re-run this month:\n"
                 "         gcloud run jobs execute yt-weekly --region=asia-east1 "
                 f"--project={C.GCP_PROJECT} --wait")


def fetch_shorts_ids(*, project: str | None = None) -> set[str]:
    """API Shorts (all news-dept channels) ∪ the workbook list. Fatal if the API table is unreadable."""
    client = _client(project)
    api = {r.video_id for r in client.query(
        f"SELECT video_id FROM `{C.YT_METADATA_TABLE}` WHERE creator_content_type = 'shorts'"
    ).result()}
    try:
        workbook = {str(r.video_id).strip() for r in client.query(
            f"SELECT DISTINCT video_id FROM `{C.YT_SHORTS_TABLE}`").result() if r.video_id}
    except Exception as exc:  # noqa: BLE001 — the API list alone covers every recent month
        print(f"  WARNING: could not read {C.YT_SHORTS_TABLE} ({type(exc).__name__})")
        workbook = set()
    print(f"  shorts list: {len(api)} from the weekly API pull, {len(workbook)} from yt_shorts, "
          f"{len(api | workbook)} combined")
    return api | workbook


def to_export_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """
    BigQuery rows -> the exact shape `extract.load_yt_exports` returns, so
    `attach_text` and everything after it cannot tell the two sources apart.

    `標籤` in the CSV was `', '.join(snippet.tags)` (news_period.py), and empty
    cells read back as NaN; both are reproduced here, because `enrich` splits the
    tags on commas and treats NaN as "no export coverage".

    Empty must be `np.nan`, not `pd.NA`: `strip_boilerplate` starts with
    `if not tags`, and `bool(pd.NA)` raises (that is how the first 2026-10 dry
    run died).
    """
    def tags(v):
        items = [str(t) for t in (v if v is not None else []) if str(t).strip()]
        return ", ".join(items) if items else np.nan

    def text(v):
        return v if isinstance(v, str) and v.strip() else np.nan

    out = pd.DataFrame({
        "video_id": rows["video_id"].astype(str),
        "yt_title": rows["title"].map(text),
        "yt_tags": rows["tags"].map(tags),
        "yt_description": rows["description"].map(text),
    })
    return out.drop_duplicates("video_id", keep="last").set_index("video_id")


def fetch_text(video_ids, *, project: str | None = None) -> pd.DataFrame:
    from google.cloud import bigquery

    ids = sorted({str(v) for v in video_ids})
    rows = _client(project).query(
        f"SELECT video_id, title, tags, description FROM `{C.YT_METADATA_TABLE}` "
        "WHERE video_id IN UNNEST(@ids)",
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ArrayQueryParameter("ids", "STRING", ids)]),
    ).result().to_dataframe()
    out = to_export_frame(rows) if len(rows) else to_export_frame(
        pd.DataFrame(columns=["video_id", "title", "tags", "description"]))
    print(f"  weekly pull text: {len(out)}/{len(ids)} video(s) "
          f"(tags {out['yt_tags'].notna().sum()}, desc {out['yt_description'].notna().sum()})")
    return out


def check_coverage(df: pd.DataFrame, yt: pd.DataFrame) -> None:
    """Exit if too many of the month's rows have no text — the pull is missing a channel or a span."""
    if df.empty:
        return
    covered = df["video_id"].astype(str).isin(yt.index)
    share = covered.mean()
    if share < MIN_TEXT_COVERAGE:
        missing = df.loc[~covered, "video_id"].head(10).tolist()
        sys.exit(f"ERROR: only {covered.sum()}/{len(df)} ({share:.0%}) of the month's videos are in "
                 f"{C.YT_METADATA_TABLE} (need {MIN_TEXT_COVERAGE:.0%}). Nothing was written.\n"
                 f"       e.g. {missing}\n"
                 "       Run yt-weekly with --start <first day of the month> to backfill, then re-run.")
    if (~covered).any():
        print(f"  not in the weekly pull (likely Private): {df.loc[~covered, 'video_id'].tolist()}")
