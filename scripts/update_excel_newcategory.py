"""
Update the `NewCategory` column in data/2024-2026新聞YT list.xlsx using the
cascade classifier (DistilBERT -> Gemini).

Target rows (only these get (re)classified):
    type == "video"  AND  ProgramName != "Newscasts"          (real news videos)
    AND ( NewCategory is empty  OR  NewCategory == "Others" )  (unset, or the
          retired 10th class that must be re-mapped into the 9-class scheme)

Everything else (shorts, Newscasts, already-labeled non-Others rows) is left
untouched. The label is the INTERNAL class name (e.g. "Tech and Business").

The main-sheet `NewCategory` column is a FORMULA (VLOOKUP from the `newcategory`
sheet), so this script does NOT write the workbook (openpyxl would strip every
formula's cached value). Instead it emits a CSV matching the `newcategory`
sheet schema -> paste it at the bottom of that sheet; the main-sheet formula
fills in on Excel recalc.

Output: results/cascade/newcategory_append.csv

Usage:
    python scripts/update_excel_newcategory.py --dry-run      # preview counts
    python scripts/update_excel_newcategory.py                # classify (cascade)
    python scripts/update_excel_newcategory.py --no-gemini    # DistilBERT only
    python scripts/update_excel_newcategory.py --threshold 0.70
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

# Load .env up front — the API-key check below runs before gemini_classify is
# imported, so we must load the key here or Gemini is silently skipped.
load_dotenv(PROJECT_ROOT / ".env")

XLSX = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
SHEET = "video_report_TaiwanPlusNews_V_v"
NEWCAT_COL = "NewCategory"

# Newscasts / show-segment programs that must NOT be classified. The reliable
# signal is the `program` column (ProgramName is inconsistently filled). These
# 3 programs are newscasts even though ProgramName often isn't "Newscasts".
NEWSCAST_PROGRAMS = {"What's Up Taiwan", "TaiwanPlus News", "Here's What Happened"}


def classifiable_mask(df: pd.DataFrame) -> pd.Series:
    """Real news videos eligible for a semantic label (excludes newscasts/shorts)."""
    return ((df["type"] == "video")
            & (df["ProgramName"] != "Newscasts")
            & (~df["program"].isin(NEWSCAST_PROGRAMS)))


def target_mask(df: pd.DataFrame, scope: str = "backfill") -> pd.Series:
    """
    scope='backfill' : only rows needing a label — empty OR retired 'Others'.
    scope='all'      : every classifiable row (re-label everything for a
                       methodology-consistent column; old labels were from a
                       weaker model with the IR label-noise problem).
    """
    base = classifiable_mask(df)
    if scope == "all":
        return base
    nc = df[NEWCAT_COL].astype(str).str.strip().str.lower()
    return base & (df[NEWCAT_COL].isna() | (nc == "others"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--xlsx", type=Path, default=XLSX)
    p.add_argument("--sheet", default=SHEET)
    p.add_argument("--threshold", type=float, default=0.80)
    p.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"))
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-gemini", action="store_true")
    p.add_argument("--scope", choices=["backfill", "all"], default="backfill",
                   help="'backfill' = only empty/Others rows; "
                        "'all' = re-label every classifiable row (consistent column)")
    p.add_argument("--dry-run", action="store_true", help="print target counts, no classify/write")
    args = p.parse_args()

    if not args.xlsx.exists():
        sys.exit(f"ERROR: {args.xlsx} not found")

    print(f"Reading {args.xlsx.name} / sheet {args.sheet} ...")
    df = pd.read_excel(args.xlsx, sheet_name=args.sheet)
    mask = target_mask(df, args.scope)
    tgt = df[mask].copy()
    print(f"Total rows: {len(df)}   Scope: {args.scope}   Target rows: {len(tgt)}")
    if args.scope == "backfill":
        nc = df[NEWCAT_COL].astype(str).str.strip().str.lower()
        print(f"  - empty NewCategory : {(mask & df[NEWCAT_COL].isna()).sum()}")
        print(f"  - 'Others' re-run   : {(mask & (nc=='others')).sum()}")

    if args.dry_run:
        print("\n[dry-run] no classification, no write.")
        return
    if tgt.empty:
        print("Nothing to do.")
        return

    # --- Classify (reuse cascade pieces) ---------------------------------
    from distilbert_infer import predict as distilbert_predict
    t0 = time.time()
    tgt = distilbert_predict(tgt)
    print(f"DistilBERT scored {len(tgt)} rows in {time.time()-t0:.0f}s "
          f"(mean conf {tgt['confidence_score'].mean():.3f})")

    route = tgt["confidence_score"] < args.threshold
    tgt["gemini_category"] = pd.NA
    n_route = int(route.sum())
    print(f"Low-confidence (< {args.threshold}): {n_route} ({n_route/len(tgt):.1%}) -> Gemini")

    use_gemini = not args.no_gemini and n_route > 0 and os.environ.get("GEMINI_API_KEY")
    if use_gemini:
        from gemini_classify import DEFAULT_TRAIN, build_fewshot_block, make_client, run as gemini_run
        print(f"Calling Gemini on {n_route} rows (est ~${n_route*0.001:.2f}) ...")
        fewshot = build_fewshot_block(DEFAULT_TRAIN, args.shots)
        client = make_client()
        gem = gemini_run(tgt[route].copy(), client, args.model, fewshot, args.workers)
        tgt.loc[route, "gemini_category"] = gem["gemini_category"].values
    elif not args.no_gemini and not os.environ.get("GEMINI_API_KEY"):
        print("WARNING: GEMINI_API_KEY not set — DistilBERT-only for all rows.")

    use_gem = route & tgt["gemini_category"].notna()
    tgt["final_category"] = tgt["predicted_category"].where(~use_gem, tgt["gemini_category"])
    n_changed = int((use_gem & (tgt["gemini_category"] != tgt["predicted_category"])).sum())
    print(f"\nClassified {len(tgt)} rows. Gemini overrode DistilBERT on {n_changed} rows.")
    print("final_category distribution:")
    print(tgt["final_category"].value_counts().to_string())

    # --- Output as a `newcategory`-sheet-ready CSV -----------------------
    # The main-sheet NewCategory column is a FORMULA (VLOOKUP from the
    # `newcategory` sheet), so we never write the workbook directly — that
    # would strip every formula's cached value. Instead we emit rows matching
    # the `newcategory` sheet schema; paste them at the bottom of that sheet
    # and the main-sheet formula fills in automatically.
    from distilbert_infer import combined_text
    tgt["combined_text"] = [combined_text(getattr(r, "video_title", None), getattr(r, "Tag", None))
                            for r in tgt.itertuples(index=False)]
    tgt["new_category"] = tgt["final_category"]

    ncs_cols = ["video_id", "time_published", "video_title", "video_length", "program",
                "views", "video_url", "VOD ID", "ContentCategoryName", "Tag",
                "combined_text", "predicted_category", "confidence_score",
                "top_3_predictions", "new_category"]
    out = tgt.reindex(columns=ncs_cols)
    fname = "newcategory_full.csv" if args.scope == "all" else "newcategory_append.csv"
    out_path = PROJECT_ROOT / "results" / "cascade" / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")  # BOM for clean Excel paste
    print(f"\nSaved {len(out)} rows (newcategory schema): {out_path}")
    if args.scope == "all":
        print("=> scope=all: this REPLACES the `newcategory` sheet's data rows "
              "(every classifiable video, uniformly cascade-labeled).")
    else:
        print("=> Paste at the bottom of the `newcategory` sheet (new video_ids only); "
              "the main-sheet NewCategory formula resolves them on recalc.")


if __name__ == "__main__":
    main()
