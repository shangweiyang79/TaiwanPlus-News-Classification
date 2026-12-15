"""
Gemini-assisted label cleaning for retraining (hybrid route #2).

Problem
-------
The training labels come from the source `ContentCategoryName` mapping. The
`International Relations` bucket is a dumping ground: `Asia-Pacific`,
`Diplomacy`, `War in Ukraine`, `Middle East`, `Europe`, `International News`
all default-map to IR, but many items are really about climate/disasters,
trade/economy, or have China/US as the primary actor. DistilBERT trained on
these noisy labels learns to reproduce the noise.

Fix
---
Re-examine the rows in ONE class (default `International Relations`, the known
noisy bucket) with Gemini few-shot. Adopt Gemini's label ONLY when:
    - Gemini disagrees with the source-mapped label, AND
    - Gemini confidence >= --threshold (default 0.85)
Otherwise keep the original label. This is deliberately conservative: it only
moves clearly-mislabeled IR rows out, and never touches the clean buckets
(unless --from-class all).

The output is a drop-in replacement split CSV (same columns, `target_category`
overwritten with the cleaned label) plus an `_audit.csv` with full provenance
so the relabeling can be reviewed before retraining.

IMPORTANT — measurement caveat
-------------------------------
If you clean train/val but evaluate the retrained model on the ORIGINAL noisy
test labels, accuracy may look LOWER (the cleaned model stops reproducing
noise). Clean the test set the same way (or build a human-verified test set)
to measure the real benefit. See CLAUDE.md / memory.

Usage
-----
    python scripts/clean_labels_gemini.py --input data/splits/train.csv
    python scripts/clean_labels_gemini.py --input data/splits/val.csv
    python scripts/clean_labels_gemini.py --input data/splits/test.csv --from-class all
    # reuse already-computed Gemini predictions (e.g. test set):
    python scripts/clean_labels_gemini.py --input data/splits/test.csv \
        --gemini-cache results/gemini/test_gemini.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from gemini_classify import (  # noqa: E402
    DEFAULT_MODEL,
    CLASSES, DEFAULT_TRAIN, build_fewshot_block, make_client, run,
)

OUT_DIR = PROJECT_ROOT / "data" / "splits"


def clean(df: pd.DataFrame, gem: pd.DataFrame, from_class: str,
          threshold: float) -> pd.DataFrame:
    """Merge Gemini predictions onto df and apply the conservative relabel rule."""
    out = df.copy()
    # gem is aligned positionally to the examined subset; merge by video_id if possible
    if "video_id" in out.columns and "video_id" in gem.columns:
        gcols = ["video_id", "gemini_category", "gemini_confidence", "gemini_reasoning"]
        out = out.merge(gem[gcols], on="video_id", how="left")
    else:
        for c in ["gemini_category", "gemini_confidence", "gemini_reasoning"]:
            out[c] = gem[c].values if c in gem.columns else None

    out["original_category"] = out["target_category"]

    examined = (out["target_category"] == from_class) if from_class != "all" \
        else out["target_category"].notna()
    disagree = examined & out["gemini_category"].notna() \
        & (out["gemini_category"] != out["target_category"]) \
        & out["gemini_category"].isin(CLASSES)
    confident = out["gemini_confidence"].fillna(0) >= threshold
    relabel = disagree & confident

    out["target_category"] = out["original_category"].where(~relabel, out["gemini_category"])
    out["was_relabeled"] = relabel
    return out


def report(out: pd.DataFrame, from_class: str) -> None:
    n_rel = int(out["was_relabeled"].sum())
    examined = out if from_class == "all" else out[out["original_category"] == from_class]
    print(f"\n{'=' * 60}")
    print(f"Examined: {len(examined)} rows (from-class={from_class!r})")
    print(f"Relabeled: {n_rel} rows ({n_rel/max(len(examined),1):.1%} of examined)")
    print(f"{'=' * 60}")

    if n_rel:
        print("\nRelabel flow (original -> cleaned):")
        flow = (out[out["was_relabeled"]]
                .groupby(["original_category", "target_category"])
                .size().sort_values(ascending=False))
        for (o, c), n in flow.items():
            print(f"  {o:<24} -> {c:<24} {n:>4}")

        print("\nSample relabels (up to 12):")
        s = out[out["was_relabeled"]].head(12)
        for _, r in s.iterrows():
            t = str(r["video_title"])[:70]
            print(f"  [{r['gemini_confidence']:.2f}] {r['original_category']} -> "
                  f"{r['target_category']}: {t}")

    print("\nClass distribution AFTER cleaning:")
    print(out["target_category"].value_counts().to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--from-class", default="International Relations",
                   help="only relabel rows currently in this class "
                        "('all' to examine every row; default: International Relations)")
    p.add_argument("--threshold", type=float, default=0.85,
                   help="min Gemini confidence to override a label (default: 0.85)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gemini-cache", type=Path, default=None,
                   help="reuse precomputed Gemini predictions CSV instead of re-calling")
    p.add_argument("--out", type=Path, default=None,
                   help="cleaned split path (default: <input stem>_cleaned.csv)")
    args = p.parse_args()

    if not args.input.exists():
        sys.exit(f"ERROR: input not found: {args.input}")

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows from {args.input.name}")

    # Which rows need a Gemini call?
    if args.from_class != "all":
        subset = df[df["target_category"] == args.from_class].copy()
    else:
        subset = df.copy()
    print(f"Rows to examine with Gemini: {len(subset)}")

    if args.gemini_cache and args.gemini_cache.exists():
        print(f"Reusing Gemini predictions from {args.gemini_cache}")
        gem = pd.read_csv(args.gemini_cache)
    else:
        fewshot = build_fewshot_block(DEFAULT_TRAIN, args.shots)
        client = make_client()
        gem = run(subset, client, args.model, fewshot, args.workers)

    out = clean(df, gem, args.from_class, args.threshold)
    report(out, args.from_class)

    # Drop-in replacement: keep original split columns, target_category cleaned
    base_cols = [c for c in df.columns if c != "target_category"] + ["target_category"]
    out_path = args.out or OUT_DIR / f"{args.input.stem}_cleaned.csv"
    out[base_cols].to_csv(out_path, index=False)
    print(f"\nSaved cleaned split: {out_path}")

    audit_cols = [c for c in ["video_id", "video_title", "ContentCategoryName",
                              "original_category", "gemini_category",
                              "gemini_confidence", "gemini_reasoning",
                              "target_category", "was_relabeled"] if c in out.columns]
    audit_path = OUT_DIR / f"{args.input.stem}_clean_audit.csv"
    out[audit_cols].to_csv(audit_path, index=False)
    print(f"Saved audit trail: {audit_path}")


if __name__ == "__main__":
    main()
