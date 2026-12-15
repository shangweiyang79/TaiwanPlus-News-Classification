"""
Build `video_program` — one row per video, across ALL THREE channels.

Why this exists as its own table rather than a column on `video_news_category`:
that table is, by design, only the rows the classifier was allowed to touch —
news-channel, non-bulletin. The three bulletins and the two other channels are
absent from it, and they are ~20% of the year's videos and the channel's biggest
branded shows. Program-level performance analysis therefore cannot be served by
the label table at all; it needs a dimension covering everything the metrics
table covers.

The `program` column already on `video_news_category` is also not reusable: its
2026-01..06 values were backfilled from the workbook while 2026-07 onwards came
from the title rules, so one concept carries two vocabularies (the workbook
emits `Special Report` and `others`, which no rule can produce).

    python -m pipeline.build_program_dim --month 2026-07
    python -m pipeline.build_program_dim --all
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys

import pandas as pd

from . import config as C
from .extract import month_bounds
from .program import add_program, unattributed

BQ_SCHEMA = [
    ("video_id", "STRING", "REQUIRED"),
    ("program", "STRING", "NULLABLE"),
    # 'derived' | 'override' — the same question `video_news_category.source`
    # answers for labels: which path decided this row. Without it an operator
    # cannot tell a rule's output from their own correction, and the monthly
    # unattributed count cannot exclude rows already dealt with.
    ("program_source", "STRING", "NULLABLE"),
    ("channel_display_name", "STRING", "NULLABLE"),
    ("publish_date", "DATE", "NULLABLE"),
    ("video_length", "INTEGER", "NULLABLE"),
    ("derived_at", "DATE", "NULLABLE"),
]

SOURCE_DERIVED = "derived"
SOURCE_OVERRIDE = "override"


def fetch_videos(month: str | None, *, project: str | None = None) -> pd.DataFrame:
    """Videos from the metrics table. No channel filter — that is the point."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project or C.GCP_PROJECT)
    where, params = "", []
    if month:
        start, end = month_bounds(month)
        if start < C.SOURCE_TABLE_START:
            sys.exit(f"ERROR: {month} predates the source table "
                     f"(starts {C.SOURCE_TABLE_START}).")
        where = ("WHERE time_published >= TIMESTAMP(@start) "
                 "AND time_published < TIMESTAMP(@end)")
        params = [bigquery.ScalarQueryParameter("start", "STRING", start),
                  bigquery.ScalarQueryParameter("end", "STRING", end)]

    query = f"""
        SELECT video_id, video_title, video_length, channel_display_name,
               DATE(time_published) AS publish_date
        FROM `{C.source_ref()}`
        {where}
        ORDER BY time_published
    """
    job = client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params))
    df = job.result().to_dataframe()
    print(f"  BigQuery: {len(df)} rows from {C.SOURCE_TABLE}"
          f"{' [' + month + ']' if month else ' (all)'}")
    return df


def fetch_overrides(*, project: str | None = None) -> pd.DataFrame:
    """
    Hand-assigned programs, keyed by video_id. Absent table means none yet.

    These win over the rules unconditionally. They exist because some titles
    carry no program signal at all and no rule can invent one: `Finding Formosa`
    stopped suffixing its titles in 2026-07, and the channel cannot stand in for
    the suffix because that channel also carries ordinary news clips.
    """
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound

    client = bigquery.Client(project=project or C.GCP_PROJECT)
    try:
        rows = client.query(
            f"SELECT video_id, program FROM `{C.program_override_ref()}`"
        ).result().to_dataframe()
    except NotFound:
        print(f"  no override table ({C.PROGRAM_OVERRIDE_TABLE}) — using rules only")
        return pd.DataFrame(columns=["video_id", "program"])
    print(f"  overrides: {len(rows)} hand-assigned row(s)")
    return rows


def fetch_shorts_ids(*, project: str | None = None) -> set[str]:
    """
    Known Shorts: `yt_shorts` (workbook, monthly) ∪ the weekly API pull
    (`YouTube_data.video_metadata`, creator_content_type = 'shorts'). A Short's
    program is always `新聞短片`.

    The weekly pull is what keeps a standalone `--month` / `--all` rebuild from
    lagging a month behind `yt_shorts`. Each read failing is only a warning: the
    list passed to `run` by run_month still covers the month being built.
    """
    from google.cloud import bigquery

    client = bigquery.Client(project=project or C.GCP_PROJECT)
    ids: set[str] = set()
    for table, where in ((C.YT_SHORTS_TABLE, ""),
                         (C.YT_METADATA_TABLE, " WHERE creator_content_type = 'shorts'")):
        try:
            rows = client.query(f"SELECT DISTINCT video_id FROM `{table}`{where}").result()
            got = {str(r.video_id).strip() for r in rows if r.video_id}
        except Exception as exc:  # noqa: BLE001 — any read failure degrades the same way
            print(f"  WARNING: could not read {table} ({type(exc).__name__})")
            continue
        print(f"  shorts: {len(got)} id(s) from {table}")
        ids |= got
    return ids


def build(df: pd.DataFrame, overrides: pd.DataFrame,
          *, shorts_ids: set[str] | None = None,
          derived_at: _dt.date | None = None) -> pd.DataFrame:
    """Derive (Shorts -> 新聞短片), then let any override win."""
    vid = df["video_id"].astype(str).str.strip()
    is_short = vid.isin(shorts_ids or set())
    out = pd.DataFrame({
        "video_id": vid,
        "program": add_program(df.assign(_is_short=is_short), short_col="_is_short"),
        "program_source": SOURCE_DERIVED,
        "channel_display_name": df["channel_display_name"],
        "publish_date": pd.to_datetime(df["publish_date"], errors="coerce").dt.date,
        "video_length": pd.to_numeric(df["video_length"], errors="coerce").astype("Int64"),
        "derived_at": derived_at or _dt.date.today(),
    })
    if not overrides.empty:
        by_id = dict(zip(overrides["video_id"].astype(str).str.strip(),
                         overrides["program"]))
        hit = out["video_id"].isin(by_id)
        out.loc[hit, "program"] = out.loc[hit, "video_id"].map(by_id)
        out.loc[hit, "program_source"] = SOURCE_OVERRIDE
        print(f"  {hit.sum()} row(s) taken from the override table")
    return out


def report_unattributed(out: pd.DataFrame,
                        shorts_ids: set[str] | None = None) -> pd.DataFrame:
    """
    Print the rows an operator needs to look at, and why they matter.

    A video on a non-news channel that lands on the default program has almost
    certainly lost its title suffix. Left alone it is absorbed into the largest
    bucket and the show's numbers quietly shrink. Rows already resolved by an
    override are excluded — including ones an operator confirmed ARE plain
    clips — so this is work remaining rather than a running total that never
    shrinks. It ran to 20 before the 2026 backlog was adjudicated; steady state
    is the handful each new month brings.
    """
    # Shorts are settled by rule (always 新聞短片), so they are never open.
    pending = out[(out["program_source"] == SOURCE_DERIVED)
                  & ~out["video_id"].isin(shorts_ids or set())]
    open_rows = unattributed(pending)
    print(f"  unattributed on non-news channels: {len(open_rows)} awaiting a decision")
    for _, r in open_rows.iterrows():
        length = "" if pd.isna(r.video_length) else f"{int(r.video_length)}s"
        print(f"    {r.video_id}  {str(r.publish_date):<12} {length:>6}  "
              f"{r.channel_display_name}")
    if len(open_rows):
        print(f"    -> add the real ones to `{C.PROGRAM_OVERRIDE_TABLE}` "
              "(video_id, program, note)")
    return open_rows


def upsert(out: pd.DataFrame, *, project: str | None = None,
           overwrite: bool = True, dry_run: bool = False) -> None:
    """
    MERGE on video_id.

    `overwrite` defaults to ON here, opposite to the label table. Nothing in
    this table is hand-edited in place — corrections live in the override table
    and are re-applied on every build — so there is no operator work to destroy,
    and improving a rule has to be able to reach rows already written.
    """
    if out.empty:
        print("  nothing to write")
        return

    target = C.program_ref()
    if dry_run:
        print(f"  --dry-run: would upsert {len(out)} row(s) into {target}")
        return

    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound

    client = bigquery.Client(project=project or C.GCP_PROJECT)
    try:
        client.get_table(target)
    except NotFound:
        client.create_table(bigquery.Table(target, schema=[
            bigquery.SchemaField(n, t, mode=m) for n, t, m in BQ_SCHEMA]))
        print(f"  created {target}")

    staging = f"{target}_staging"
    client.load_table_from_dataframe(
        out, staging,
        job_config=bigquery.LoadJobConfig(
            write_disposition="WRITE_TRUNCATE",
            schema=[bigquery.SchemaField(n, t, mode="NULLABLE")
                    for n, t, _ in BQ_SCHEMA],
        )).result()

    cols = [n for n, _, _ in BQ_SCHEMA]
    matched = ("WHEN MATCHED THEN UPDATE SET "
               + ", ".join(f"T.{c} = S.{c}" for c in cols if c != "video_id")
               ) if overwrite else ""
    job = client.query(f"""
        MERGE `{target}` T
        USING `{staging}` S
        ON T.video_id = S.video_id
        {matched}
        WHEN NOT MATCHED THEN
          INSERT ({', '.join(cols)}) VALUES ({', '.join('S.' + c for c in cols)})
    """)
    job.result()
    print(f"  BigQuery: {job.num_dml_affected_rows} row(s) affected in {C.PROGRAM_TABLE}")
    client.delete_table(staging, not_found_ok=True)


def run(month: str | None = None, *, project: str | None = None,
        dry_run: bool = False, shorts_ids: set[str] | None = None) -> pd.DataFrame:
    """`shorts_ids`: the month's Shorts list, unioned with `yt_shorts`."""
    print("[program] BUILD DIMENSION")
    df = fetch_videos(month, project=project)
    if df.empty:
        print("  nothing to do")
        return df
    known = fetch_shorts_ids(project=project) | set(shorts_ids or ())
    out = build(df, fetch_overrides(project=project), shorts_ids=known)
    print(f"  Shorts in this build: {int(out['video_id'].isin(known).sum())} -> {C.DEFAULT_PROGRAM}")
    counts = out["program"].value_counts()
    print("  " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    report_unattributed(out, known)
    upsert(out, project=project, dry_run=dry_run)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--month", help="YYYY-MM")
    g.add_argument("--all", action="store_true",
                   help="rebuild every row (cheap: the table starts 2026-01)")
    ap.add_argument("--project", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.project:
        C.require_project()
    run(None if args.all else args.month, project=args.project, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
