"""
Stage 4 — Load: upsert one row per video into BigQuery, plus a CSV for the
Excel workflow.

The output table holds exactly one row per `video_id`. `run_date` is therefore
"when this row was last written", not "when this label was first produced".

Re-running a month does NOT relabel rows that are already there. That default is
deliberate: labels get corrected by hand (a broken title, a boundary call the
editor disagrees with), those corrections live nowhere else, and a scheduled
monthly job overwriting them silently would destroy work with no trace. Pass
`--overwrite` to actually replace existing rows.
"""

from __future__ import annotations

import datetime as _dt
import tempfile
from pathlib import Path

import pandas as pd

from . import config as C

BQ_SCHEMA = [
    ("video_id", "STRING", "REQUIRED"),
    ("new_category", "STRING", "NULLABLE"),
    ("confidence", "FLOAT", "NULLABLE"),
    ("source", "STRING", "NULLABLE"),
    ("bite_reel", "BOOL", "NULLABLE"),
    ("model_version", "STRING", "NULLABLE"),
    ("run_date", "DATE", "NULLABLE"),
    # `publish_date` is copied in so the table can be filtered by time without
    # joining back to the metrics table — and because that join is not total:
    # a video can leave the metrics table (unlisted/removed) while its label
    # stays valid, and an INNER JOIN would silently drop it.
    ("publish_date", "DATE", "NULLABLE"),
    # Neither exists in the BigQuery source. `tags` is REPEATED, matching
    # social_hub.vod_category — the pipeline feeds the model a space-joined
    # string, but that form loses the boundaries of multi-word tags
    # ("Cross-Strait Relations"), which is exactly what tag-level analysis needs.
    ("tags", "STRING", "REPEATED"),
    ("program", "STRING", "NULLABLE"),
]


def to_output_frame(df: pd.DataFrame, *, run_date: _dt.date | None = None) -> pd.DataFrame:
    """Project the working frame down to the seven output columns, typed for BQ."""
    out = pd.DataFrame({
        "video_id": df["video_id"].astype(str).str.strip(),
        "new_category": df["new_category"],
        "confidence": pd.to_numeric(df["confidence"], errors="coerce").round(4),
        "source": df["source"],
        "bite_reel": df["bite_reel"] if "bite_reel" in df else pd.NA,
        # Derived per row from `source`, so a row never names a model that did
        # not touch it — see config.model_version_for.
        "model_version": df["source"].map(C.model_version_for),
        "run_date": run_date or _dt.date.today(),
        "publish_date": (pd.to_datetime(df["time_published"], errors="coerce").dt.date
                         if "time_published" in df else pd.NaT),
        "tags": df["tag_list"] if "tag_list" in df else [[] for _ in range(len(df))],
        "program": df["program"] if "program" in df else pd.NA,
    })
    out["bite_reel"] = out["bite_reel"].astype("boolean")  # nullable BOOL, not object
    # A row with no label carries no information into the table and would only
    # occupy the video_id, blocking a later successful run from inserting it.
    dropped = out["new_category"].isna().sum()
    if dropped:
        print(f"  {dropped} unlabelled row(s) not written (they stay eligible next run)")
    return out[out["new_category"].notna()].reset_index(drop=True)


def write_csv(out: pd.DataFrame, out_dir: str | Path, name: str,
              *, project: str | None = None) -> None:
    """
    Write the paste-into-Excel CSV, locally or to GCS.

    `out_dir` may be a `gs://` prefix. In a Cloud Run Job it has to be: the
    container filesystem is discarded on exit, so a purely local write produces
    a run that reports success and leaves the operator with nothing.
    """
    from . import storage

    local = (Path(tempfile.gettempdir()) if storage.is_uri(out_dir) else Path(out_dir)) / name
    local.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: without the BOM, Excel on a zh-TW system reads UTF-8 as cp950
    # and every Chinese field comes out as mojibake.
    out.to_csv(local, index=False, encoding="utf-8-sig")
    print(f"  CSV: {local}  ({len(out)} rows)")
    if storage.is_uri(out_dir):
        storage.upload(local, f"{str(out_dir).rstrip('/')}/{name}", project=project)


def existing_ids(video_ids, *, project: str | None = None) -> set[str]:
    """The subset of `video_ids` that already has a row in the output table.

    Used by `--only-missing` / `--catch-up` to skip the paid classification of
    rows the MERGE would not write anyway (it never overwrites by default).
    A missing table means nothing is classified yet.
    """
    ids = sorted({str(v) for v in video_ids})
    if not ids:
        return set()
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound

    client = bigquery.Client(project=project or C.GCP_PROJECT)
    try:
        rows = client.query(
            f"SELECT video_id FROM `{C.target_ref()}` WHERE video_id IN UNNEST(@ids)",
            job_config=bigquery.QueryJobConfig(query_parameters=[
                bigquery.ArrayQueryParameter("ids", "STRING", ids)]),
        ).result()
    except NotFound:
        return set()
    return {r.video_id for r in rows}


def ensure_table(client, table_ref: str) -> None:
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound

    try:
        client.get_table(table_ref)
    except NotFound:
        table = bigquery.Table(table_ref, schema=[
            bigquery.SchemaField(n, t, mode=m) for n, t, m in BQ_SCHEMA])
        client.create_table(table)
        print(f"  created {table_ref}")


def upsert(out: pd.DataFrame, *, project: str | None = None,
           overwrite: bool = False, dry_run: bool = False) -> None:
    """MERGE on video_id. Inserts new videos; updates existing ones only if overwrite."""
    if out.empty:
        print("  nothing to write")
        return

    target = C.target_ref()
    if dry_run:
        print(f"  --dry-run: would upsert {len(out)} row(s) into {target} "
              f"(overwrite={overwrite})")
        return

    from google.cloud import bigquery

    client = bigquery.Client(project=project or C.GCP_PROJECT)
    ensure_table(client, target)

    staging = f"{target}_staging"
    client.load_table_from_dataframe(
        out, staging,
        job_config=bigquery.LoadJobConfig(
            write_disposition="WRITE_TRUNCATE",
            # REPEATED must survive: `tags` is an array, and declaring it
            # NULLABLE makes pyarrow reject the list values outright
            # ("Expected bytes, got a 'list' object") — which is a load-time
            # crash AFTER the whole month has been classified and paid for.
            # REQUIRED is still relaxed to NULLABLE so a row missing a value
            # lands in staging and is caught by the MERGE rather than killing
            # the load.
            schema=[bigquery.SchemaField(
                        n, t, mode=("REPEATED" if m == "REPEATED" else "NULLABLE"))
                    for n, t, m in BQ_SCHEMA],
        )).result()

    cols = [n for n, _, _ in BQ_SCHEMA]
    matched = ("WHEN MATCHED THEN UPDATE SET "
               + ", ".join(f"T.{c} = S.{c}" for c in cols if c != "video_id")
               ) if overwrite else ""
    merge = f"""
        MERGE `{target}` T
        USING `{staging}` S
        ON T.video_id = S.video_id
        {matched}
        WHEN NOT MATCHED THEN
          INSERT ({', '.join(cols)}) VALUES ({', '.join('S.' + c for c in cols)})
    """
    job = client.query(merge)
    job.result()
    stats = job.num_dml_affected_rows
    print(f"  BigQuery: {stats} row(s) affected in {C.TARGET_TABLE} "
          f"({'overwrite on' if overwrite else 'existing rows preserved'})")
    if not overwrite and stats < len(out):
        print(f"  {len(out) - stats} row(s) already existed and were left untouched "
              "— pass --overwrite to relabel them")
    client.delete_table(staging, not_found_ok=True)


def run(df: pd.DataFrame, month: str, *, project: str | None = None,
        overwrite: bool = False, dry_run: bool = False,
        out_dir: str | Path = C.OUT_DIR, name_suffix: str = "") -> pd.DataFrame:
    print("[4/4] LOAD")
    if df.empty:
        print("  nothing to load")
        return df
    out = to_output_frame(df)
    # A dry run must not take the real file's name: results/monthly/ and
    # gs://…/outputs/ hold the CSV that was pasted into the workbook, and a
    # 2026-11-10 dry run (no Gemini, Shorts unlabelled) overwrote the local
    # category_2026-10.csv. It had to be restored from GCS.
    # `name_suffix` ("_missing") does the same for --only-missing / --catch-up
    # runs, whose CSV holds only the few rows that were filled in.
    name = f"category_{month}{name_suffix}{'_dryrun' if dry_run else ''}.csv"
    write_csv(out, out_dir, name, project=project)
    upsert(out, project=project, overwrite=overwrite, dry_run=dry_run)
    return out
