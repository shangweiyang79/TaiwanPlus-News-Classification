"""
Validate the China ↔ US Relations boundary fix (Fix 2) on saved test predictions.

Prerequisite: run the training notebook through the new "SAVE TEST PREDICTIONS"
cell (inserted after evaluate_improved_model). That cell writes:
    data/splits/test_predictions.csv

The fix: when the model predicts "China Relations" but the title contains a
strong US-actor signal (Trump, Pentagon, White House, etc.), override to
"US Relations". Addresses China Relations P=0.488 and US Relations R=0.558.

Usage:
    python scripts/validate_boundary_fix.py
    python scripts/validate_boundary_fix.py --predictions path/to/test_predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import classification_report, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from international_news_splitter import has_us_actor  # noqa: E402

DEFAULT_PREDS = PROJECT_ROOT / "data" / "splits" / "test_predictions.csv"

TARGET_CLASSES = [
    "China Relations", "Culture and Lifestyle", "Environment and Climate",
    "International Relations", "Military", "Politics",
    "Social and Rights", "Tech and Business", "US Relations",
]


def apply_boundary_fix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Override predicted_category from China Relations → US Relations when
    the video title contains a US-actor pattern.
    """
    df = df.copy()
    mask = (
        (df["predicted_category"] == "China Relations")
        & df["video_title"].fillna("").apply(has_us_actor)
    )
    df["predicted_fixed"] = df["predicted_category"].copy()
    df.loc[mask, "predicted_fixed"] = "US Relations"
    df["fix_applied"] = mask
    return df


def delta_report(y_true, y_before, y_after) -> None:
    """Show per-class P / R / F1 before vs after, highlighting changed rows."""
    classes = sorted(set(y_true))
    p_b, r_b, f_b, s = precision_recall_fscore_support(
        y_true, y_before, labels=classes, zero_division=0)
    p_a, r_a, f_a, _ = precision_recall_fscore_support(
        y_true, y_after,  labels=classes, zero_division=0)

    print(f"\n{'Class':<30} {'P_bef':>6} {'P_aft':>6} {'R_bef':>6} {'R_aft':>6} "
          f"{'F1_bef':>7} {'F1_aft':>7} {'Supp':>6}")
    print("-" * 90)
    for cls, pb, pa, rb, ra, fb, fa, sup in zip(
            classes, p_b, p_a, r_b, r_a, f_b, f_a, s):
        changed = abs(fa - fb) > 0.001
        marker = " ←" if changed else ""
        print(f"{cls:<30} {pb:>6.3f} {pa:>6.3f} {rb:>6.3f} {ra:>6.3f} "
              f"{fb:>7.3f} {fa:>7.3f} {int(sup):>6}{marker}")

    # Overall
    acc_b = (pd.Series(y_before) == pd.Series(y_true)).mean()
    acc_a = (pd.Series(y_after)  == pd.Series(y_true)).mean()
    print("-" * 90)
    print(f"{'Overall accuracy':<30} {'':>6} {'':>6} {'':>6} {'':>6} "
          f"{acc_b:>7.3f} {acc_a:>7.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDS,
                        help=f"path to test_predictions.csv (default: {DEFAULT_PREDS})")
    args = parser.parse_args()

    if not args.predictions.exists():
        print(f"ERROR: predictions file not found: {args.predictions}")
        print("Run the training notebook through the 'SAVE TEST PREDICTIONS' cell first.")
        sys.exit(1)

    df = pd.read_csv(args.predictions)
    print(f"Loaded {len(df)} test predictions from {args.predictions}")
    print(f"Columns: {list(df.columns)}")

    required = {"video_title", "target_category", "predicted_category"}
    if not required.issubset(df.columns):
        print(f"ERROR: missing columns {required - set(df.columns)}")
        sys.exit(1)

    df = apply_boundary_fix(df)
    n_fixed = df["fix_applied"].sum()
    print(f"\nBoundary fix applied to {n_fixed} of {len(df)} samples "
          f"({n_fixed/len(df):.1%})")

    # Show overridden samples
    if n_fixed > 0:
        print("\nOverridden samples (China Relations → US Relations):")
        show = df[df["fix_applied"]][["video_title", "target_category",
                                      "predicted_category", "predicted_fixed"]]
        show = show.copy()
        show["video_title"] = show["video_title"].str.slice(0, 80)
        print(show.to_string(index=False))

    # Before / after report
    print("\n=== Before vs After — per-class P / R / F1 ===")
    delta_report(df["target_category"], df["predicted_category"],
                 df["predicted_fixed"])

    # Full classification report after fix
    print("\n=== Full classification report AFTER fix ===")
    print(classification_report(df["target_category"], df["predicted_fixed"],
                                zero_division=0))

    # Save fixed predictions
    out_path = args.predictions.parent / "test_predictions_fixed.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved fixed predictions: {out_path}")


if __name__ == "__main__":
    main()
