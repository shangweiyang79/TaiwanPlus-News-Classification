"""
Monthly news-classification run — the single entry point.

    python -m pipeline.run_month --month 2026-07 --from-bq      # v13+: inputs from BigQuery
    python -m pipeline.run_month --month 2026-07 \
        --yt-export data/20260101_20260731_youtube.csv            # old: monthly CSV

Stages: extract (BigQuery + YouTube Data API pull) -> enrich (program/type + model input)
-> classify (cascade for horizontal video, Gemini for Shorts) -> load (upsert into
BigQuery + a CSV for the Excel workflow).

The `video_program` dimension is refreshed first and separately. It covers all
three channels including the bulletins the classifier excludes, so it is what
program-level performance analysis reads — see pipeline/build_program_dim.py.

Last, once every month's labels are written, the related topics (`video_news_topics`)
are filled in for any classified video that has none — see pipeline/topics.py. If that
step fails the labels stand and the run exits non-zero, so the failure alert fires.

Safe to re-run: rows already in the output table are left alone unless
`--overwrite` is passed, so a repeat run only fills in what was missing.
`--only-missing` makes that cheap (skips classified rows before any model or
API call), and `--catch-up 1` — what the scheduled run uses — does it for the
previous month first, for the videos that reached the metrics table after the 5th.

Dry runs
--------
    --dry-run     do everything except write to BigQuery (the CSV is still written,
                  as category_<month>_dryrun.csv so the real one is never replaced)
    --no-gemini   no paid API calls at all; horizontal rows fall back to
                  DistilBERT alone and Shorts are left unlabelled
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import (bq_inputs, build_program_dim, classify, config as C, enrich,
               extract, load, storage, topics)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m pipeline.run_month",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--month", required=True, metavar="YYYY-MM",
                   help="month to classify, e.g. 2026-07. Use `last` for the "
                        "previous calendar month (or `this` for the current one) — "
                        "Cloud Scheduler cannot compute a date string, so a "
                        "scheduled run needs this.")
    p.add_argument("--program-dim-only", action="store_true",
                   help="only refresh the video_program dimension for --month (and "
                        "the --catch-up months before it), then exit: no model, no "
                        "paid API, no freshness check. Run weekly by the "
                        "news-classify-program-weekly trigger so the retention index "
                        "(YouTube_data.v_retention_index) can classify the current "
                        "month's videos before the 5th.")
    p.add_argument("--topics-only", action="store_true",
                   help="only fill in missing related topics (video_news_topics), then "
                        "exit. Covers every month; --month is not used.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-bq", action="store_true",
                     help="read titles/tags/descriptions and the Shorts list from "
                          f"{C.YT_METADATA_TABLE} (kept current by the weekly "
                          "yt-weekly job) instead of monthly CSVs. Fails if that "
                          "table has not been refreshed since the month closed. "
                          "This is how the Cloud Run Job is invoked from v13.")
    src.add_argument("--yt-export", type=str, nargs="+", metavar="CSV",
                     help="YouTube Data API pull(s) supplying titles, tags and "
                          "descriptions. Local paths or gs:// URIs.")
    src.add_argument("--input-prefix", metavar="GS_URI",
                     help="resolve inputs by convention under this prefix: "
                          f"<prefix>/{storage.API_PATTERN.format(month='YYYY-MM')} and "
                          f"<prefix>/{storage.SHORTS_PATTERN.format(month='YYYY-MM')}. "
                          "How the Cloud Run Job was invoked up to v12.")
    p.add_argument("--shorts-export", type=str, default=None, metavar="CSV",
                   help="extra list of Shorts (any column holding video ids). With "
                        "--from-bq it is unioned in — use it for a Private Short the "
                        "API cannot see. Otherwise it is the month's main list.")
    p.add_argument("--workbook", type=Path, default=C.WORKBOOK,
                   help="workbook supplying the `shorts` sheet ID list. Absent in "
                        "the container, where --shorts-export carries it instead.")
    p.add_argument("--allow-no-shorts-list", action="store_true",
                   help="proceed even when no Shorts list resolves. Off by default: "
                        "with no list every Short is silently routed through the "
                        "horizontal cascade, which is the wrong model for them.")
    p.add_argument("--threshold", type=float, default=C.CASCADE_THRESHOLD,
                   help=f"cascade escalation threshold (default {C.CASCADE_THRESHOLD})")
    p.add_argument("--overwrite", action="store_true",
                   help="relabel video_ids already in the output table. OFF by "
                        "default so hand-corrected labels survive a re-run.")
    p.add_argument("--only-missing", action="store_true",
                   help="classify only video_ids that are not in the output table "
                        "yet. A plain re-run would pay to classify the whole month "
                        "again and then write only the new rows; this skips the "
                        "rest before any model or API call. CSV: "
                        "category_<month>_missing.csv.")
    p.add_argument("--catch-up", type=int, default=0, metavar="N",
                   help="before --month, run the N previous months with "
                        "--only-missing (needs --from-bq). The metrics table is "
                        "still filling in the month's last days on the 5th — "
                        "2026-10 had 495 videos on 11-05 and 503 by 11-10 — so "
                        "the scheduled run uses --catch-up 1 to pick those up a "
                        "month later instead of never.")
    p.add_argument("--dry-run", action="store_true",
                   help="skip the BigQuery write; still writes the CSV")
    p.add_argument("--no-gemini", action="store_true",
                   help="no paid API calls (DistilBERT only; Shorts left unlabelled)")
    p.add_argument("--no-bite-reel", action="store_true",
                   help="skip the bite_reel video pass (the expensive part of Shorts)")
    p.add_argument("--no-topics", action="store_true",
                   help="skip the related-topics step (also skipped by --no-gemini)")
    p.add_argument("--no-program-dim", action="store_true",
                   help="skip refreshing the video_program dimension. That step is "
                        "independent of classification (all three channels, no "
                        "model, no API) — skip it only when re-running the "
                        "classifier alone.")
    p.add_argument("--model", default=C.GEMINI_MODEL)
    p.add_argument("--workers", type=int, default=C.GEMINI_WORKERS)
    p.add_argument("--project", default=None, help=f"GCP project (default {C.GCP_PROJECT})")
    p.add_argument("--out-dir", type=str, default=str(C.OUT_DIR),
                   help="where the paste-into-Excel CSV goes. Accepts a gs:// "
                        "prefix — required in the container, whose filesystem is "
                        "discarded when the job exits.")
    return p


def resolve_month(month: str) -> str:
    """`last` -> the previous calendar month; `this` -> the current one;
    anything else passes through."""
    import datetime as dt
    today = dt.date.today()
    if month.lower() == "this":
        return f"{today.year:04d}-{today.month:02d}"
    if month.lower() != "last":
        return month
    prev = today.replace(day=1) - dt.timedelta(days=1)
    return f"{prev.year:04d}-{prev.month:02d}"


def previous_months(month: str, n: int) -> list[str]:
    """The n calendar months before `month`, oldest first."""
    y, m = map(int, month.split("-"))
    out = []
    for _ in range(n):
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
        out.append(f"{y:04d}-{m:02d}")
    return out[::-1]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.month = resolve_month(args.month)
    if args.only_missing and args.overwrite:
        parser.error("--only-missing skips exactly the rows --overwrite would relabel")
    if args.catch_up and not args.from_bq:
        parser.error("--catch-up needs --from-bq (the CSV inputs are per month)")
    C.require_project()
    t0 = time.time()

    if args.program_dim_only:
        # Weekly refresh for the retention index. build_program_dim reads the
        # Shorts list itself (yt_shorts ∪ video_metadata), so nothing else from
        # the classification inputs is needed — and the --from-bq freshness
        # check must NOT run here: it fails by design for a month not yet closed.
        for month in previous_months(args.month, args.catch_up) + [args.month]:
            print(f"=== video_program refresh: {month} ===")
            build_program_dim.run(month, project=args.project, dry_run=args.dry_run)
            print()
        print(f"Done in {time.time() - t0:.0f}s.")
        return 0

    if args.topics_only:
        code = run_topics(args)
        print(f"\nDone in {time.time() - t0:.0f}s.")
        return code

    print(f"=== monthly classification run: {args.month} ===")
    print(f"    model_version: {C.MODEL_VERSION}")
    if args.dry_run:
        print("    DRY RUN — BigQuery will not be written")

    known_shorts: set[str] = set()
    if args.from_bq:
        print(f"    inputs: {C.YT_METADATA_TABLE} (weekly pull)")
        bq_inputs.assert_fresh(args.month, project=args.project)
        known_shorts = bq_inputs.fetch_shorts_ids(project=args.project)
        yt_exports = []
        shorts_export = (storage.localize(args.shorts_export, project=args.project)
                         if args.shorts_export else None)
    elif args.input_prefix:
        yt_exports, shorts_export = storage.resolve_month_inputs(
            args.input_prefix, args.month, project=args.project)
    else:
        yt_exports = [storage.localize(p, project=args.project) for p in args.yt_export]
        shorts_export = (storage.localize(args.shorts_export, project=args.project)
                         if args.shorts_export else None)

    for month in previous_months(args.month, args.catch_up):
        print(f"\n=== catch-up: {month} (only videos not classified yet) ===")
        run_one(month, args, yt_exports, shorts_export, known_shorts, only_missing=True)
        print(f"\n=== {args.month} ===")

    run_one(args.month, args, yt_exports, shorts_export, known_shorts,
            only_missing=args.only_missing)

    code = 0 if args.no_topics or args.no_gemini else run_topics(args)
    print(f"\nDone in {time.time() - t0:.0f}s.")
    return code


def run_topics(args) -> int:
    """0, or 1 on any failure: the labels are already written, so report, don't raise."""
    print()
    try:
        topics.run(project=args.project, model=args.model, workers=args.workers,
                   dry_run=args.dry_run)
        return 0
    except Exception as e:  # noqa: BLE001 — whatever broke, the labels above stand
        print(f"ERROR: related topics failed ({type(e).__name__}: {e}). The primary "
              "labels are written; the next run fills in the missing topics.")
        return 1


def run_one(month: str, args, yt_exports, shorts_export, known_shorts: set[str],
            *, only_missing: bool) -> None:
    # Runs FIRST, and unconditionally, because it shares nothing with the
    # classifier: it reads all three channels straight from the metrics table,
    # covers the bulletins the classifier excludes, and needs neither the model
    # nor the paid API. Placing it after the stages below would tie program
    # attribution to a classification run succeeding — and the months where
    # classification fails are exactly the months you still want the show
    # numbers for. (Safe on a catch-up month too: MERGE on video_id, and
    # hand-assigned programs come from the override table.)
    if not args.no_program_dim:
        # The month's Shorts list, so its Shorts land on 新聞短片 even before
        # they reach `yt_shorts`. Workbook deliberately not read here (slow, and
        # enrich reads it anyway); the weekly pull / export covers the month.
        month_shorts = (enrich.load_shorts_ids(None, shorts_export, known_shorts)
                        if shorts_export else set(known_shorts))
        build_program_dim.run(month, project=args.project, dry_run=args.dry_run,
                              shorts_ids=month_shorts)
        print()

    df = extract.run(month, yt_exports, project=args.project,
                     text_from_bq=args.from_bq)
    if df.empty:
        print("\nNothing to classify.")
        return

    df = enrich.run(df, workbook=args.workbook, shorts_export=shorts_export,
                    require_shorts_list=not args.allow_no_shorts_list,
                    extra_shorts_ids=known_shorts)
    if df.empty:
        print("\nEvery row was filtered out (all newscasts?).")
        return

    if only_missing:
        done = load.existing_ids(df["video_id"], project=args.project)
        df = df[~df["video_id"].astype(str).isin(done)].reset_index(drop=True)
        print(f"  only-missing: {len(done)} already classified, {len(df)} to classify")
        for row in df.itertuples():
            kind = "Short" if getattr(row, "type", "") == "Shorts" else "video"
            print(f"    {row.video_id}  {kind:5s}  {str(getattr(row, 'video_title', ''))[:60]}")
        if df.empty:
            print("  nothing missing")
            return

    df = classify.run(df, threshold=args.threshold, no_gemini=args.no_gemini,
                      bite_reel=not args.no_bite_reel,
                      model=args.model, workers=args.workers)

    load.run(df, month, project=args.project, overwrite=args.overwrite,
             dry_run=args.dry_run, out_dir=args.out_dir,
             name_suffix="_missing" if only_missing else "")


if __name__ == "__main__":
    sys.exit(main())
