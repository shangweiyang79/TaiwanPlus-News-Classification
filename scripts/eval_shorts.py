"""
Compare every Shorts classification variant against the human-labelled gold set.

Answers the two questions this experiment exists for:

  1. Is DistilBERT usable on Shorts at all, or is it out-of-distribution enough
     (Tag empty in 443/450 rows) that we should go pure Gemini?
  2. Does rebuilding the missing Tag signal from title hashtags / the video
     Description actually recover accuracy — measured on the SAME rows, so the
     with-description subset is a like-for-like comparison?

Gold = the `CORRECT_LABEL` column a human filled in data/shorts/shorts_review.csv.
Rows left blank are skipped, so this can be run on a partially-labelled sheet.

Also prints a CONFIDENCE CALIBRATION check. CLAUDE.md claims DistilBERT is
"confidently wrong" on Shorts, which is the assumption that decides whether the
cascade's confidence gate works here at all. This measures it instead of
assuming it.

Usage:
    python scripts/eval_shorts.py
    python scripts/eval_shorts.py --review data/shorts/shorts_review.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from gemini_classify import CLASSES  # noqa: E402
from hybrid_cascade import THRESHOLDS, acc  # noqa: E402  — reuse the sweep's helpers

SHORTS_DIR = PROJECT_ROOT / "data" / "shorts"
RESULTS_DIR = PROJECT_ROOT / "results" / "shorts"
VARIANTS = ["title", "hash", "desc"]
VARIANT_LABEL = {"title": "title only", "hash": "title+hashtags", "desc": "title+hashtags+desc"}
GOLD_COL = "CORRECT_LABEL"


def load_gold(review: Path) -> pd.DataFrame:
    rev = pd.read_csv(review)
    if GOLD_COL not in rev.columns:
        sys.exit(f"ERROR: {review.name} has no {GOLD_COL} column")
    gold = rev[rev[GOLD_COL].notna() & (rev[GOLD_COL].astype(str).str.strip() != "")].copy()
    gold[GOLD_COL] = gold[GOLD_COL].astype(str).str.strip()

    # Hand-typed labels pick up typos ("Militart"). Snap only unambiguous near
    # misses and say so; anything genuinely ambiguous still stops the run rather
    # than quietly scoring against a guess.
    bad = sorted(set(gold[GOLD_COL]) - set(CLASSES))
    if bad:
        import difflib
        fixes, unresolved = {}, []
        for label in bad:
            close = difflib.get_close_matches(label, CLASSES, n=2, cutoff=0.85)
            if len(close) == 1 or (len(close) == 2 and
                                   difflib.SequenceMatcher(None, label, close[0]).ratio()
                                   - difflib.SequenceMatcher(None, label, close[1]).ratio() > 0.1):
                fixes[label] = close[0]
            else:
                unresolved.append(label)
        if unresolved:
            sys.exit(f"ERROR: unrecognised label(s) in {review.name}: {unresolved}\n"
                     f"Valid: {CLASSES}\n(see data/shorts/REVIEW_INSTRUCTIONS.md)")
        for wrong, right in fixes.items():
            n = int((gold[GOLD_COL] == wrong).sum())
            print(f"NOTE: {review.name}: treating {wrong!r} as {right!r} ({n} row(s)) "
                  f"— fix the sheet if that is not what you meant.")
        gold[GOLD_COL] = gold[GOLD_COL].replace(fixes)
    keep = ["video_id", GOLD_COL, "has_description"]
    if "UNSURE" in gold.columns:
        keep.append("UNSURE")
    return gold[keep]


def anchoring_report(blind: pd.DataFrame, anchored: pd.DataFrame,
                     preds: dict[str, pd.DataFrame], variant: str) -> None:
    """
    How much did showing the models' answers move the labels?

    The anchored round put a model's answer in front of the labeller on every row;
    the blind round re-labelled a subset of the SAME rows from the video. Where the
    two disagree, the anchored label is the suspect one — it was formed from the
    same text the model saw, not from the video.
    """
    both = blind.merge(anchored, on="video_id", suffixes=("_blind", "_anchored"))
    if both.empty:
        return
    same = both[f"{GOLD_COL}_blind"] == both[f"{GOLD_COL}_anchored"]
    print(f"\n### Anchoring check — {len(both)} rows labelled both ways\n")
    print(f"blind label == anchored label : {int(same.sum())}/{len(both)} ({same.mean():.1%})")
    print(f"changed after watching        : {int((~same).sum())}")

    if "UNSURE" in blind.columns:
        unsure = blind["UNSURE"].notna() & (blind["UNSURE"].astype(str).str.strip() != "")
        print(f"still unsure after watching   : {int(unsure.sum())}/{len(blind)}")

    # The number the anchored round structurally could not produce.
    y = blind.set_index("video_id")[GOLD_COL]
    f = preds[variant].reindex(y.index)
    if "gemini" in f.columns:
        wrong_both = ((f["distilbert"] != y) & (f["gemini"] != y))
        ok = f["distilbert"].notna() & f["gemini"].notna()
        print(f"\nBOTH models wrong             : {int(wrong_both[ok].sum())}/{int(ok.sum())} "
              f"({wrong_both[ok].mean():.1%})")
        print("  (the anchored round could not measure this at all: 118/119 of its labels "
              "were one of the two shown suggestions)")


def load_predictions() -> dict[str, pd.DataFrame]:
    """{variant: df indexed by video_id with distilbert/gemini columns}."""
    preds = {}
    for v in VARIANTS:
        db_path = RESULTS_DIR / f"shorts_distilbert_{v}.csv"
        gm_path = RESULTS_DIR / f"shorts_gemini_{v}.csv"
        if not db_path.exists():
            sys.exit(f"ERROR: missing {db_path}\n"
                     f"  python scripts/distilbert_infer.py --input data/shorts/shorts_all.csv "
                     f"--text-col text_{v} --out {db_path}")
        db = pd.read_csv(db_path).set_index("video_id")
        frame = pd.DataFrame({
            "distilbert": db["predicted_category"],
            "confidence": db["confidence_score"],
        })
        if gm_path.exists():
            gm = pd.read_csv(gm_path).set_index("video_id")
            frame["gemini"] = gm["gemini_category"]
        preds[v] = frame
    return preds


def variant_table(gold: pd.DataFrame, preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (model, variant): overall / with-desc / without-desc accuracy."""
    has_desc = gold.set_index("video_id")["has_description"].astype(bool)
    y = gold.set_index("video_id")[GOLD_COL]
    rows = []

    for model in ("distilbert", "gemini"):
        for v in VARIANTS:
            frame = preds[v]
            if model not in frame.columns:
                continue
            p = frame[model].reindex(y.index)
            ok = p.notna()
            if not ok.any():
                continue
            sub_w = ok & has_desc.reindex(y.index).fillna(False)
            sub_n = ok & ~has_desc.reindex(y.index).fillna(False)
            rows.append({
                "model": model,
                "variant": VARIANT_LABEL[v],
                "n": int(ok.sum()),
                "accuracy": acc(y[ok], p[ok]),
                "acc_with_desc": acc(y[sub_w], p[sub_w]) if sub_w.any() else float("nan"),
                "n_with_desc": int(sub_w.sum()),
                "acc_no_desc": acc(y[sub_n], p[sub_n]) if sub_n.any() else float("nan"),
                "n_no_desc": int(sub_n.sum()),
                "mean_conf": (frame["confidence"].reindex(y.index)[ok].mean()
                              if model == "distilbert" else float("nan")),
            })
    return pd.DataFrame(rows)


def cascade_table(gold: pd.DataFrame, preds: dict[str, pd.DataFrame], variant: str) -> pd.DataFrame:
    """Threshold sweep: route DistilBERT's conf<tau rows to Gemini."""
    frame = preds[variant]
    if "gemini" not in frame.columns:
        return pd.DataFrame()
    y = gold.set_index("video_id")[GOLD_COL]
    f = frame.reindex(y.index).dropna(subset=["distilbert", "gemini"])
    y = y.reindex(f.index)

    rows = []
    for tau in THRESHOLDS:
        use_gem = f["confidence"] < tau
        cascade = f["distilbert"].where(~use_gem, f["gemini"])
        rows.append({
            "threshold": tau,
            "cascade_acc": acc(y, cascade),
            "pct_to_gemini": use_gem.mean(),
            "n_gemini_calls": int(use_gem.sum()),
        })
    return pd.DataFrame(rows)


def calibration(gold: pd.DataFrame, preds: dict[str, pd.DataFrame], variant: str) -> pd.DataFrame:
    """Is DistilBERT's confidence informative on Shorts, or is it confidently wrong?"""
    y = gold.set_index("video_id")[GOLD_COL]
    f = preds[variant].reindex(y.index).dropna(subset=["distilbert"])
    y = y.reindex(f.index)
    correct = (f["distilbert"] == y)

    bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    rows = []
    for lo, hi in bins:
        m = (f["confidence"] >= lo) & (f["confidence"] < hi)
        if not m.any():
            continue
        rows.append({
            "confidence": f"{lo:.1f}-{hi if hi <= 1 else 1.0:.1f}",
            "n": int(m.sum()),
            "distilbert_acc": correct[m].mean(),
            "mean_conf": f.loc[m, "confidence"].mean(),
        })
    return pd.DataFrame(rows)


def fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda x: f"{x:.3f}")


def to_md(df: pd.DataFrame) -> str:
    """Markdown table without pulling in `tabulate` for one call site."""
    def cell(x) -> str:
        if isinstance(x, float):
            return "-" if pd.isna(x) else f"{x:.3f}"
        return str(x)

    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--review", type=Path, default=SHORTS_DIR / "shorts_review.csv")
    p.add_argument("--blind-review", type=Path,
                   default=SHORTS_DIR / "shorts_blind_review.csv",
                   help="video-derived gold from build_shorts_review.py --blind; "
                        "preferred for the headline numbers when present")
    p.add_argument("--anchored-only", action="store_true",
                   help="ignore the blind round even if it exists")
    p.add_argument("--cascade-variant", default="desc", choices=VARIANTS,
                   help="which text variant to run the cascade sweep on (default: desc)")
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "shorts_eval_summary.md")
    args = p.parse_args()

    if not args.review.exists():
        sys.exit(f"ERROR: {args.review} not found — run build_shorts_review.py first")

    anchored = load_gold(args.review)
    total = len(pd.read_csv(args.review))
    if anchored.empty:
        sys.exit(f"No labelled rows yet: fill the {GOLD_COL} column in {args.review.name}\n"
                 f"(instructions: data/shorts/REVIEW_INSTRUCTIONS.md)")

    blind = None
    if not args.anchored_only and args.blind_review.exists():
        b = load_gold(args.blind_review)
        if not b.empty:
            blind = b

    preds = load_predictions()

    # Blind gold is the trustworthy one: labelled from the video, with no model
    # answer on screen. The anchored round measures preference between two shown
    # options, so its absolute accuracies run high.
    gold = blind if blind is not None else anchored
    source = ("BLIND (labelled from the video, no suggestions shown)"
              if blind is not None else "ANCHORED (suggestions shown — accuracies inflated)")

    table = variant_table(gold, preds)
    casc = cascade_table(gold, preds, args.cascade_variant)
    calib = calibration(gold, preds, args.cascade_variant)

    n_desc = int(gold["has_description"].astype(bool).sum())
    header = (f"Gold set: {source}\n{len(gold)} rows "
              f"({n_desc} with description, {len(gold) - n_desc} without)")

    print("\n" + "=" * 78)
    print(header)
    print("=" * 78)
    if blind is not None:
        anch_table = variant_table(anchored, preds)
        print(f"\n### Anchored round for contrast ({len(anchored)}/{total} rows)\n")
        print(fmt(anch_table[["model", "variant", "n", "accuracy"]]))
    print("\n### Accuracy by model x text variant\n")
    print(fmt(table))
    if not calib.empty:
        print(f"\n### DistilBERT confidence calibration (text_{args.cascade_variant})\n")
        print(fmt(calib))
    if not casc.empty:
        print(f"\n### Cascade sweep (text_{args.cascade_variant}: route conf<tau to Gemini)\n")
        print(fmt(casc))
    if blind is not None:
        anchoring_report(blind, anchored, preds, args.cascade_variant)

    # --- verdict ---------------------------------------------------------
    lines = []
    if not table.empty:
        db_best = table[table["model"] == "distilbert"].nlargest(1, "accuracy").iloc[0]
        gm = table[table["model"] == "gemini"]
        lines.append(f"DistilBERT best : {db_best['accuracy']:.3f}  ({db_best['variant']})")
        if not gm.empty:
            gm_best = gm.nlargest(1, "accuracy").iloc[0]
            gap = gm_best["accuracy"] - db_best["accuracy"]
            lines.append(f"Gemini best     : {gm_best['accuracy']:.3f}  ({gm_best['variant']})")
            lines.append(f"Gap (Gemini - DistilBERT): {gap:+.3f}")
            best_casc = casc.nlargest(1, "cascade_acc").iloc[0] if not casc.empty else None
            if best_casc is not None:
                lines.append(f"Best cascade    : {best_casc['cascade_acc']:.3f} "
                             f"at tau={best_casc['threshold']:.2f} "
                             f"({best_casc['pct_to_gemini']:.0%} of rows -> Gemini)")
            if gap >= 0.05:
                lines.append("\nVERDICT: Gemini leads by >=5pts -> use PURE GEMINI for Shorts.")
            elif best_casc is not None and best_casc["cascade_acc"] > max(
                    gm_best["accuracy"], db_best["accuracy"]) + 0.005:
                lines.append(f"\nVERDICT: cascade at tau={best_casc['threshold']:.2f} beats both "
                             f"-> use the cascade for Shorts.")
            else:
                lines.append("\nVERDICT: no variant clearly wins; prefer the cheaper option "
                             "and re-check with more labelled rows.")
    print("\n### Verdict\n")
    print("\n".join(lines))

    if len(gold) < 60:
        print(f"\nNOTE: only {len(gold)} labelled rows — differences under ~0.10 are noise "
              "at this sample size. Label more before treating the verdict as final.")

    # --- write markdown summary -------------------------------------------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    md = [f"# Shorts classification evaluation\n", f"{header}\n",
          "## Accuracy by model x text variant\n", to_md(table), ""]
    if not calib.empty:
        md += [f"## DistilBERT confidence calibration (text_{args.cascade_variant})\n",
               to_md(calib), ""]
    if not casc.empty:
        md += [f"## Cascade sweep (text_{args.cascade_variant})\n", to_md(casc), ""]
    md += ["## Verdict\n", "```", "\n".join(lines), "```"]
    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
