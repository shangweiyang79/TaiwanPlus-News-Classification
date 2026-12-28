"""
Related topics — every category a video is substantially about (1-3), stored in
`video_news_topics`, one row per video.

`new_category` stays the single primary label and is never touched here. This is a
separate table because that one holds hand corrections and is not overwritten by
default, while topics must be free to be re-run whenever the prompt changes. What
readers see ("related topics") is `topics` minus `new_category`, computed in the
views, so correcting a primary label is reflected without re-running anything.

It labels whatever is in `video_news_category` and not here yet, so the 2026 backfill
and the monthly run are the same code, and a failed row is simply picked up next time.

    python -m pipeline.topics --dry-run          # how many are missing; no API call
    python -m pipeline.topics --limit 20         # label and write 20
    python -m pipeline.topics                    # everything missing
    python -m pipeline.topics --overwrite        # relabel rows from an older prompt/model

Quality, measured on 40 videos labelled blind by the editor (2026-12-28, prompt
topics-p4): precision 0.853, recall 0.853; `new_category` alone reaches recall 0.453.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys

import pandas as pd

from . import config as C
import gemini_topics as G  # noqa: E402 — scripts/ is put on the path by config

BQ_SCHEMA = [
    ("video_id", "STRING", "REQUIRED"),
    ("topics", "STRING", "REPEATED"),
    ("reasoning", "STRING", "NULLABLE"),
    ("model_version", "STRING", "NULLABLE"),
    ("run_date", "DATE", "NULLABLE"),
]
# Written in chunks so an interrupted backfill keeps what it has already paid for.
CHUNK = 500
# A few rows can fail for good (e.g. a safety block); a run is only broken when many do.
MAX_FAILED_SHARE = 0.05


class TopicsError(RuntimeError):
    """Labelling did not complete; the primary labels are unaffected."""


def _schema(staging: bool = False):
    from google.cloud import bigquery
    # REPEATED must survive in staging (see load.upsert); REQUIRED is relaxed there.
    return [bigquery.SchemaField(
        n, t, mode="NULLABLE" if staging and m == "REQUIRED" else m) for n, t, m in BQ_SCHEMA]


def to_output_frame(video_ids, topics, reasons, version: str,
                    run_date: _dt.date | None = None) -> pd.DataFrame:
    """Rows that got an answer. Failures are left out so the next run retries them."""
    out = pd.DataFrame({"video_id": [str(v).strip() for v in video_ids],
                        "topics": list(topics), "reasoning": list(reasons)})
    out = out[out["topics"].map(len) > 0].reset_index(drop=True)
    return out.assign(model_version=version, run_date=run_date or _dt.date.today())


def ensure_table(client) -> None:
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound
    try:
        client.get_table(C.topics_ref())
    except NotFound:
        client.create_table(bigquery.Table(C.topics_ref(), schema=_schema()))
        print(f"  created {C.TOPICS_TABLE}")


def fetch_pending(client, *, overwrite: bool, version: str) -> pd.DataFrame:
    """Classified videos with no topics yet (or, with overwrite, from another version)."""
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound
    try:
        client.get_table(C.topics_ref())
    except NotFound:
        return G.fetch_rows(client)
    same = "AND t.model_version = @version" if overwrite else ""
    params = [bigquery.ScalarQueryParameter("version", "STRING", version)] if overwrite else []
    return G.fetch_rows(client, params=params, where=(
        f"NOT EXISTS (SELECT 1 FROM `{C.topics_ref()}` t "
        f"WHERE t.video_id = c.video_id {same})"))


def upsert(client, out: pd.DataFrame) -> int:
    from google.cloud import bigquery
    staging = f"{C.topics_ref()}_staging"
    client.load_table_from_dataframe(out, staging, job_config=bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE", schema=_schema(staging=True))).result()
    cols = [n for n, _, _ in BQ_SCHEMA]
    job = client.query(f"""
        MERGE `{C.topics_ref()}` T USING `{staging}` S ON T.video_id = S.video_id
        WHEN MATCHED THEN UPDATE SET {', '.join(f'T.{c} = S.{c}' for c in cols[1:])}
        WHEN NOT MATCHED THEN INSERT ({', '.join(cols)})
          VALUES ({', '.join('S.' + c for c in cols)})""")
    job.result()
    client.delete_table(staging, not_found_ok=True)
    return job.num_dml_affected_rows


def run(*, project: str | None = None, model: str = C.GEMINI_MODEL,
        workers: int = C.GEMINI_WORKERS, limit: int | None = None,
        dry_run: bool = False, overwrite: bool = False) -> int:
    """Returns the number of rows written. Raises TopicsError if too many rows failed."""
    from google.cloud import bigquery

    print("[topics] RELATED TOPICS")
    client = bigquery.Client(project=project or C.GCP_PROJECT)
    version = G.model_tag(model)
    df = fetch_pending(client, overwrite=overwrite, version=version)
    no_title = df["title"].fillna("").str.strip() == ""
    if no_title.any():
        print(f"  {int(no_title.sum())} video(s) have no title anywhere, skipped: "
              f"{df.loc[no_title, 'video_id'].head(5).tolist()}")
        df = df[~no_title]
    if limit is not None:
        df = df.head(limit)
    print(f"  {len(df)} video(s) to label with {version}")
    if df.empty or dry_run:
        return 0

    from gemini_classify import make_client
    gemini = make_client()
    ensure_table(client)
    written = failed = 0
    for i in range(0, len(df), CHUNK):
        part = df.iloc[i:i + CHUNK]
        texts = [G.build_text(t, g, d) for t, g, d in
                 zip(part["title"], part["tags"], part["description"])]
        topics, reasons = G.run(texts, gemini, model=model, workers=workers)
        bad = [(v, r) for v, t, r in zip(part["video_id"], topics, reasons) if not t]
        failed += len(bad)
        for v, r in bad[:5]:
            print(f"    failed {v}: {r[:160]}")
        out = to_output_frame(part["video_id"], topics, reasons, version)
        if not out.empty:
            written += upsert(client, out)
        print(f"  BigQuery: {written} row(s) written so far", flush=True)
    print(f"  done: {written} written, {failed} failed (retried next run)")
    if failed > max(1, MAX_FAILED_SHARE * len(df)):
        raise TopicsError(f"{failed} of {len(df)} videos failed")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="also relabel rows written by a different prompt or model")
    ap.add_argument("--workers", type=int, default=C.GEMINI_WORKERS)
    ap.add_argument("--model", default=C.GEMINI_MODEL)
    ap.add_argument("--project", default=None)
    args = ap.parse_args()
    if not args.project:
        C.require_project()
    try:
        run(project=args.project, model=args.model, workers=args.workers, limit=args.limit,
            dry_run=args.dry_run, overwrite=args.overwrite)
    except TopicsError as e:
        print(f"ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
