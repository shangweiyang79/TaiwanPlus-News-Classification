"""
Hybrid cascade: DistilBERT first, defer low-confidence rows to Gemini.

Idea
----
DistilBERT is cheap, fast, offline, and confidently correct on easy rows — but
it inherited the source-mapping label noise it was trained on, and it *guesses*
on hard rows (low softmax confidence). Gemini is slower / paid but reasons about
the true primary actor. So: keep DistilBERT where it's confident, and only spend
a Gemini call where DistilBERT is unsure.

    confidence >= tau  ->  use DistilBERT prediction   (free, instant)
    confidence <  tau  ->  use Gemini prediction       (paid, ~0.5s)

This script needs two prediction files on the SAME rows:
    results/distilbert/test_distilbert.csv   (predicted_category, confidence_score)
        -> produced by scripts/distilbert_infer.py
    results/gemini/test_gemini.csv           (gemini_category)
        -> produced by scripts/gemini_classify.py

Honest caveat
-------------
The test labels (`target_category`) are themselves derived from the source
`ContentCategoryName` mapping, so "accuracy" here really measures *agreement
with the source mapping*. DistilBERT was trained to reproduce that mapping, so
any metric on this set is biased toward DistilBERT. The genuinely informative
number is the LOW-CONFIDENCE SUBSET comparison (printed below): on the rows
DistilBERT is unsure about, is Gemini more accurate? If yes, the cascade helps
even on this biased metric — and helps more on a clean human-labeled set.

Usage
-----
    python scripts/hybrid_cascade.py
    python scripts/hybrid_cascade.py --distilbert results/distilbert/test_distilbert.csv \
                                     --gemini results/gemini/test_gemini.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEF_DB = PROJECT_ROOT / "results" / "distilbert" / "test_distilbert.csv"
DEF_GM = PROJECT_ROOT / "results" / "gemini" / "test_gemini.csv"

THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90]


def merge(db_path: Path, gm_path: Path) -> pd.DataFrame:
    db = pd.read_csv(db_path)
    gm = pd.read_csv(gm_path)

    key = "video_id" if "video_id" in db.columns and "video_id" in gm.columns else None
    gm_cols = ["gemini_category"] + (["gemini_confidence"] if "gemini_confidence" in gm.columns else [])
    if key:
        m = db.merge(gm[[key] + gm_cols], on=key, how="inner")
    else:
        # positional fallback (both derived from the same test.csv in order)
        db = db.reset_index(drop=True)
        gm = gm.reset_index(drop=True)
        for c in gm_cols:
            db[c] = gm[c]
        m = db
    return m


def acc(y_true, y_pred) -> float:
    return (pd.Series(list(y_true)).reset_index(drop=True)
            == pd.Series(list(y_pred)).reset_index(drop=True)).mean()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--distilbert", type=Path, default=DEF_DB)
    p.add_argument("--gemini", type=Path, default=DEF_GM)
    p.add_argument("--out", type=Path,
                   default=PROJECT_ROOT / "results" / "hybrid" / "test_cascade.csv")
    args = p.parse_args()

    for f in (args.distilbert, args.gemini):
        if not f.exists():
            raise SystemExit(f"ERROR: missing {f}\n"
                             "Run distilbert_infer.py and gemini_classify.py first.")

    m = merge(args.distilbert, args.gemini)
    n = len(m)
    classes = sorted(set(m["target_category"].dropna()))
    m = m[m["gemini_category"].isin(classes) & m["predicted_category"].isin(classes)
          & m["target_category"].isin(classes)].copy()
    print(f"Merged {n} rows ({len(m)} valid after dropping ERROR/Others)\n")

    db_acc = acc(m["target_category"], m["predicted_category"])
    gm_acc = acc(m["target_category"], m["gemini_category"])
    agree = (m["predicted_category"] == m["gemini_category"]).mean()

    print(f"DistilBERT alone : {db_acc:.4f}")
    print(f"Gemini alone     : {gm_acc:.4f}")
    print(f"Model agreement  : {agree:.1%}  (they disagree on {int((1-agree)*len(m))} rows)\n")

    # --- The informative number: who wins on DistilBERT's UNSURE rows? -----
    print("=== On DistilBERT's LOW-confidence rows, who is more accurate? ===")
    print(f"{'conf <':>8} {'n':>5} {'DistilBERT':>11} {'Gemini':>9} {'winner':>10}")
    print("-" * 48)
    for tau in THRESHOLDS:
        lo = m[m["confidence_score"] < tau]
        if lo.empty:
            continue
        d = acc(lo["target_category"], lo["predicted_category"])
        g = acc(lo["target_category"], lo["gemini_category"])
        winner = "Gemini" if g > d else "DistilBERT"
        print(f"{tau:>8.2f} {len(lo):>5} {d:>11.3f} {g:>9.3f} {winner:>10}")

    # --- Cascade sweep: route conf<tau to Gemini ---------------------------
    print("\n=== Cascade accuracy (route conf<tau -> Gemini) ===")
    print(f"{'tau':>6} {'cascade_acc':>12} {'%->Gemini':>11} {'vs DistilBERT':>14}")
    print("-" * 46)
    best = (None, db_acc)
    rows_out = None
    for tau in THRESHOLDS:
        use_gem = m["confidence_score"] < tau
        cascade = m["predicted_category"].where(~use_gem, m["gemini_category"])
        a = acc(m["target_category"], cascade)
        pct = use_gem.mean()
        delta = a - db_acc
        flag = " *" if a > best[1] else ""
        print(f"{tau:>6.2f} {a:>12.4f} {pct:>10.1%} {delta:>+13.4f}{flag}")
        if a > best[1]:
            best = (tau, a)
        if tau == 0.70:  # save the moderate-threshold cascade output
            mm = m.copy()
            mm["cascade_category"] = cascade
            mm["routed_to_gemini"] = use_gem
            rows_out = mm

    print("-" * 46)
    if best[0] is not None:
        print(f"Best cascade: tau={best[0]:.2f} -> {best[1]:.4f} "
              f"(+{best[1]-db_acc:.4f} over DistilBERT alone)")
    else:
        print("No cascade threshold beat DistilBERT alone on this (biased) metric.")
        print("=> See the low-confidence table above for the real signal.")

    if rows_out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        keep = [c for c in ["video_id", "video_title", "ContentCategoryName",
                            "target_category", "predicted_category", "confidence_score",
                            "gemini_category", "cascade_category", "routed_to_gemini"]
                if c in rows_out.columns]
        rows_out[keep].to_csv(args.out, index=False)
        print(f"\nSaved cascade (tau=0.70) predictions: {args.out}")


if __name__ == "__main__":
    main()
