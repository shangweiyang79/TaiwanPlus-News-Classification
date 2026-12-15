"""
Build the columns to paste into the workbook's existing `shorts` sheet.

Why not write the workbook directly
-----------------------------------
`data/2024-2026新聞YT list.xlsx` is full of formulas whose *cached values* are the
only thing pandas/openpyxl can read (the main sheet's `NewCategory` VLOOKUP, the
`Description` XLOOKUP). Saving the workbook with openpyxl rewrites every sheet and
strips those cached values workbook-wide — the same trap the NewCategory workflow
documents. So this emits a paste-ready block instead, aligned row-for-row to the
`shorts` sheet's existing order, and never touches the .xlsx.

Output columns (appended to the right of the sheet's existing 11):
    new_category   — the 9-class label, display name (Business and Economy etc.)
    confidence     — Gemini's self-reported confidence
    tags           — hashtags scraped from the title, else the workbook's own `Tag`;
                     blank where neither exists (only 104/467 Shorts have either)
    desc_tags      — topical hashtags lifted from the END of the description
                     (#NVIDIA #GTC #AI). The richest tag source: 175/467.
    yt_tags        — the Data API's 標籤 field, channel boilerplate removed
    bite_reel      — TRUE / FALSE / blank (blank = not determined, needs review)
    bite_reel_src  — where the value came from, see below

`bite_reel` resolves in strict priority order, so a KNOWN label is never replaced
by a model guess:

    1. human_verdict   — data/shorts/bite_reels_verdicts.csv, adjudicated by hand
    2. ig_list         — inside the reference list's coverage window
                         (2026-01-01 … its last entry): on the list -> TRUE,
                         absent -> FALSE
    3. transcript / video / rule / gemini_title — the detector, for rows the list
                         never covered (i.e. after its last entry)
    4. blank           — nothing determined it; NOT the same as FALSE

Layers 1-2 come from bite_reels_gold.csv, which detect_bite_reel.py --build-gold
regenerates from the reference workbook plus the verdicts file.

Usage:
    python scripts/build_shorts_sheet.py
    python scripts/build_shorts_sheet.py --xlsx-out results/shorts/shorts_sheet.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.category_mapping_v2 import to_display_label  # noqa: E402

XLSX = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
SHEET = "shorts"
ID_COL = "ID"
CATEGORY_CSV = PROJECT_ROOT / "results" / "shorts" / "shorts_gemini_final.csv"
BITE_CSV = PROJECT_ROOT / "results" / "shorts" / "shorts_bite_reel.csv"
GOLD_CSV = PROJECT_ROOT / "data" / "shorts" / "bite_reels_gold.csv"
OUT_DIR = PROJECT_ROOT / "results" / "shorts"

# `tags` goes LAST on purpose: the first four are already pasted into the live sheet,
# so appending keeps them in place and makes this a one-column paste.
NEW_COLS = ["new_category", "confidence", "bite_reel", "bite_reel_src",
            "tags", "desc_tags", "yt_tags"]
SHORTS_CSV = PROJECT_ROOT / "data" / "shorts" / "shorts_all.csv"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--xlsx", type=Path, default=XLSX)
    p.add_argument("--sheet", default=SHEET)
    p.add_argument("--categories", type=Path, default=CATEGORY_CSV)
    p.add_argument("--shorts", type=Path, default=SHORTS_CSV,
                   help="dataset from build_shorts_dataset.py; supplies the tags column")
    p.add_argument("--bite-reels", type=Path, default=BITE_CSV,
                   help="detector output; used only where no confirmed label exists")
    p.add_argument("--gold", type=Path, default=GOLD_CSV,
                   help="confirmed labels (reference list + human verdicts); these win")
    p.add_argument("--out", type=Path, default=OUT_DIR / "shorts_sheet_paste.csv")
    p.add_argument("--xlsx-out", type=Path, default=OUT_DIR / "shorts_sheet_paste.xlsx")
    args = p.parse_args()

    if not args.categories.exists():
        sys.exit(f"ERROR: {args.categories} not found — run gemini_classify.py on "
                 "data/shorts/shorts_all.csv first")

    sheet = pd.read_excel(args.xlsx, sheet_name=args.sheet)
    if ID_COL not in sheet.columns:
        sys.exit(f"ERROR: `{ID_COL}` column not found in sheet `{args.sheet}` "
                 f"(columns: {list(sheet.columns)})")
    sheet_cols = list(sheet.columns)   # snapshot before we add the helper key
    n_sheet_cols = len(sheet_cols)
    print(f"Sheet `{args.sheet}`: {len(sheet)} rows, {n_sheet_cols} columns, "
          f"key column `{ID_COL}`")
    # At least one ID in the sheet carries a leading space; without stripping it the
    # row silently fails to match and comes out blank.
    sheet["_key"] = sheet[ID_COL].astype(str).str.strip()
    n_dirty = int((sheet["_key"] != sheet[ID_COL].astype(str)).sum())
    if n_dirty:
        print(f"  ({n_dirty} ID(s) had surrounding whitespace — stripped for matching)")

    cat = pd.read_csv(args.categories)
    cat["new_category"] = cat["gemini_category"].map(to_display_label)
    cat = cat.set_index("video_id")

    out = pd.DataFrame({ID_COL: sheet[ID_COL], "_key": sheet["_key"]})
    out["new_category"] = out["_key"].map(cat["new_category"])
    out["confidence"] = out["_key"].map(cat["gemini_confidence"])

    if args.shorts.exists():
        sh = pd.read_csv(args.shorts).set_index("video_id")
        col = "tags" if "tags" in sh.columns else "hashtags"
        out["tags"] = out["_key"].map(sh[col]).fillna("")
        n_tags = int((out["tags"].astype(str).str.strip() != "").sum())
        print(f"  tags filled        : {n_tags}/{len(out)}"
              + ("" if col == "tags" else f"  (from `{col}` — re-run "
                                          "build_shorts_dataset.py for merged tags)"))

        # Two further tag columns, for asking which topics actually perform.
        # They are kept separate rather than merged into `tags` because they are
        # different kinds of thing and one is far more useful than the other:
        #
        #   desc_tags — the topical hashtag block editors write at the END of the
        #               description (#NVIDIA #JensenHuang #GTC #AI). Names real
        #               entities. Best coverage of the three.
        #   yt_tags   — the API's 標籤 field. Largely channel SEO furniture; the
        #               shared boilerplate (NEWS, Global News, TaiwanPlus…) is
        #               already stripped, so what is left is the per-video part.
        #
        # Both are blank before the API pull's coverage window — that is a gap in
        # the source data, not a bug, so they are left blank rather than filled.
        for extra in ("desc_tags", "yt_tags"):
            if extra in sh.columns:
                out[extra] = out["_key"].map(sh[extra]).fillna("")
                n = int((out[extra].astype(str).str.strip() != "").sum())
                print(f"  {extra:<18} : {n}/{len(out)}")
            else:
                out[extra] = ""
                print(f"  {extra:<18} : column absent — re-run "
                      "build_shorts_dataset.py --yt-export")
    else:
        print(f"NOTE: {args.shorts.name} not found — tag columns left blank")
        out["tags"] = out["desc_tags"] = out["yt_tags"] = ""

    # --- bite_reel: known labels first, detector only where nothing is known ----
    flag = pd.Series(pd.NA, index=out.index, dtype="object")
    src = pd.Series("", index=out.index, dtype="object")

    if args.gold.exists():
        gold = pd.read_csv(args.gold).set_index("video_id")
        g_flag = out["_key"].map(gold["is_bite_reel"])
        g_src = out["_key"].map(gold.get("match_source")).fillna("")
        known = g_flag.notna()
        flag[known] = g_flag[known]
        # match_source is "" for in-window rows the list simply didn't list
        src[known] = g_src[known].replace("", "ig_list")
        src[known & (g_src != "human_verdict") & (g_src != "")] = "ig_list"
        src[known & (g_src == "human_verdict")] = "human_verdict"
        print(f"  bite_reel known    : {int(known.sum())} from the reference list "
              f"+ verdicts ({int(pd.Series(flag[known]).astype(bool).sum())} TRUE)")
    else:
        print(f"NOTE: {args.gold.name} not found — no confirmed labels merged")

    if args.bite_reels.exists():
        bite = pd.read_csv(args.bite_reels).set_index("video_id")
        d_flag = out["_key"].map(bite["bite_reel"])
        d_src = out["_key"].map(bite.get("bite_reel_source")).fillna("")
        fill = flag.isna() & d_flag.notna()
        flag[fill] = d_flag[fill]
        src[fill] = d_src[fill].replace("", "detector")
        print(f"  bite_reel detected : {int(fill.sum())} more from the detector "
              f"(rows the reference list never covered)")
    else:
        print(f"NOTE: {args.bite_reels.name} not found — detector column skipped")

    out["bite_reel"] = flag.map({True: "TRUE", False: "FALSE"}).where(flag.notna(), "")
    out["bite_reel_src"] = src
    out = out[[ID_COL, "_key", *NEW_COLS]]

    matched = out["new_category"].notna()
    print(f"  categories matched : {int(matched.sum())}/{len(out)}")
    if (~matched).any():
        missing = sheet.loc[~matched.values, ID_COL].tolist()
        print(f"  UNMATCHED {len(missing)} row(s) — left blank, not guessed: "
              f"{missing[:5]}{' …' if len(missing) > 5 else ''}")
    if "bite_reel" in out:
        n_flag = int((out["bite_reel"] == "TRUE").sum())
        n_blank = int((out["bite_reel"] == "").sum())
        print(f"  bite_reel TRUE     : {n_flag}   (blank / undetermined: {n_blank})")

    out = out.drop(columns=["_key"]).fillna("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.out}")
    try:
        out.to_excel(args.xlsx_out, index=False)
        print(f"Saved: {args.xlsx_out}   (paste-friendly, no encoding to worry about)")
    except Exception as e:  # noqa: BLE001 — openpyxl optional at this step
        print(f"(xlsx not written: {type(e).__name__}: {e})")

    # If a previous run's columns are already in the sheet, target THOSE rather than
    # appending — otherwise a re-run silently produces a second copy of every column.
    existing = [i for i, c in enumerate(sheet_cols) if str(c) in NEW_COLS]
    if existing:
        first_free = min(existing) + 1
        already = [str(sheet_cols[i]) for i in existing]
        missing = [c for c in NEW_COLS if c not in already]
        print(f"\nSheet already contains {len(already)} of these columns "
              f"({', '.join(already)}).")
        if missing:
            print(f"  New this time: {', '.join(missing)}")
    else:
        first_free = n_sheet_cols + 1
    col_letter = chr(ord("A") + first_free - 1) if first_free <= 26 else "?"
    print(f"\nTo merge: open the `{args.sheet}` sheet, put the header in "
          f"{col_letter}1 and paste the {len(NEW_COLS)} value columns into "
          f"{col_letter}2 downward.")
    print(f"  Rows are already in the sheet's own order — verify by checking that "
          f"column {col_letter} ({ID_COL}) matches column A before dropping it.")
    print("  Do NOT let a script write the .xlsx: openpyxl strips every formula's "
          "cached value workbook-wide.")


if __name__ == "__main__":
    main()
