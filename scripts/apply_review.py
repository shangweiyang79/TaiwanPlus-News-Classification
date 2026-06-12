"""
Apply human corrections from a relabel-review CSV back into a cleaned split.

Workflow: clean_labels_gemini.py produces <split>_cleaned.csv + a review CSV
(data/splits/<split>_relabel_review.csv). A human fills the
`CORRECT_LABEL_if_gemini_wrong` column on rows where Gemini got it wrong
(blank = accept Gemini). This script reads those corrections and overwrites
`target_category` in <split>_cleaned.csv, yielding a human-verified split.

Matching: the review CSV has a cleaned `title` (suffix stripped) but no
video_id, so we re-derive the same cleaning on the audit CSV's titles to
recover video_id, then update the cleaned split by video_id.

Usage:
    python scripts/apply_review.py --split test
    python scripts/apply_review.py --review data/splits/test_relabel_review.csv \
        --audit data/splits/test_clean_audit.csv --cleaned data/splits/test_cleaned.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = PROJECT_ROOT / "data" / "splits"

CLASSES = {
    "International Relations", "Tech and Business", "Culture and Lifestyle",
    "China Relations", "Military", "Social and Rights", "Politics",
    "Environment and Climate", "US Relations",
}
CORR_COL = "CORRECT_LABEL_if_gemini_wrong"


def clean_title(t) -> str:
    t = str(t)
    for s in [r"｜TaiwanPlus News", r"\|TaiwanPlus News",
              r"- TaiwanPlus News", r"TaiwanPlus News"]:
        t = re.sub(s, "", t, flags=re.IGNORECASE)
    return t.strip(" ｜|-").strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split", default="test", help="split name (default: test)")
    p.add_argument("--review", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--cleaned", type=Path)
    args = p.parse_args()

    review = args.review or SPLITS / f"{args.split}_relabel_review.csv"
    audit = args.audit or SPLITS / f"{args.split}_clean_audit.csv"
    cleaned = args.cleaned or SPLITS / f"{args.split}_cleaned.csv"
    for f in (review, audit, cleaned):
        if not f.exists():
            sys.exit(f"ERROR: missing {f}")

    rev = pd.read_csv(review)
    corr = rev[rev[CORR_COL].notna() & (rev[CORR_COL].astype(str).str.strip() != "")].copy()
    corr[CORR_COL] = corr[CORR_COL].astype(str).str.strip()
    print(f"Corrections in review file: {len(corr)}")
    if corr.empty:
        print("Nothing to apply.")
        return

    bad = set(corr[CORR_COL]) - CLASSES
    if bad:
        sys.exit(f"ERROR: invalid label(s) in corrections: {bad}\nValid: {sorted(CLASSES)}")

    aud = pd.read_csv(audit)
    aud["_t"] = aud["video_title"].map(clean_title)
    df = pd.read_csv(cleaned)

    applied = 0
    for _, r in corr.iterrows():
        title = str(r["title"]).strip()
        hits = aud[aud["_t"] == title]
        if len(hits) == 0:
            print(f"  [skip] no audit match: {title!r}")
            continue
        if len(hits) > 1:
            print(f"  [warn] {len(hits)} audit matches for {title!r}; updating all")
        for vid in hits["video_id"]:
            mask = df["video_id"] == vid
            old = df.loc[mask, "target_category"].iloc[0] if mask.any() else "?"
            df.loc[mask, "target_category"] = r[CORR_COL]
            applied += int(mask.sum())
            print(f"  [ok] {title[:60]!r}: {old} -> {r[CORR_COL]}")

    df.to_csv(cleaned, index=False)
    print(f"\nApplied {applied} correction(s). Updated: {cleaned}")
    print("Class distribution after human review:")
    print(df["target_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
