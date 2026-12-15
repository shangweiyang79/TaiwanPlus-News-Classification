"""
Build the human-labelling sheet that becomes the Shorts gold set.

Shorts have NO ground truth at all (`ContentCategoryName` is empty for all 450
rows), so "is DistilBERT any good on Shorts?" cannot be answered without one.
This samples ~120 rows for a human to label, then runs Gemini on just those rows
(3 text variants ≈ 360 calls ≈ US$0.36) instead of all 450 × 3.

Sampling — stratified on three axes:
  * description available (deliberately ~50/50, NOT the natural 148/450 rate)
    so the "does Description help?" comparison has enough n on both sides
  * period bucket (2024H2 / 2025H1 / 2025H2 / 2026H1)
  * DistilBERT's predicted class, so all 9 classes appear

Anti-anchoring: the two models' predictions are shown as `suggestion_a` /
`suggestion_b` in a per-row randomised order, with the mapping kept in a
separate key file. A reviewer who knows which column is Gemini would otherwise
bias the very comparison this gold set exists to make.

Usage:
    python scripts/build_shorts_review.py                 # writes the review sheet + key
    python scripts/build_shorts_review.py --n 150
    python scripts/build_shorts_review.py --skip-gemini   # sample only, no API calls
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from gemini_classify import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_TRAIN,
    build_fewshot_block,
    make_client,
    run as gemini_run,
)

SHORTS_CSV = PROJECT_ROOT / "data" / "shorts" / "shorts_all.csv"
DB_DIR = PROJECT_ROOT / "results" / "shorts"
OUT_DIR = PROJECT_ROOT / "data" / "shorts"
GEM_DIR = PROJECT_ROOT / "results" / "shorts"

VARIANTS = ["title", "hash", "desc"]
INPUT_DESC = {
    "title": "Shorts title only",
    "hash": "Shorts title + hashtags",
    "desc": "Shorts title + hashtags + description",
}
SEED = 42

REVIEW_COLS = [
    "video_id", "time_published", "video_url", "title_clean", "hashtags",
    "desc_lead", "has_description", "suggestion_a", "suggestion_b",
    "models_agree", "CORRECT_LABEL",
]

# Blind round: no suggestion columns at all. The labeller watches the video, so
# the truth source is richer than either model's input — which is the only way
# to measure the "both models wrong" rate, and the only way to test whether the
# description helps on rows where the title alone is genuinely insufficient.
BLIND_COLS = [
    "video_id", "time_published", "video_url", "title_clean", "hashtags",
    "desc_lead", "has_description", "UNSURE", "CORRECT_LABEL",
]


def period_bucket(ts: pd.Timestamp) -> str:
    if pd.isna(ts):
        return "unknown"
    half = "H1" if ts.month <= 6 else "H2"
    return f"{ts.year}{half}"


def round_robin_sample(df: pd.DataFrame, strata_cols: list[str], n: int,
                       seed: int = SEED) -> pd.DataFrame:
    """
    Take n rows spread as evenly as possible across strata.

    Plain `groupby().sample(frac=)` under-represents small strata (rare classes,
    thin months) — exactly the rows a category eval needs. This shuffles inside
    each stratum, then draws one row per stratum per pass until n is reached.
    """
    if len(df) <= n:
        return df.copy()
    groups = [g.sample(frac=1.0, random_state=seed)
              for _, g in df.groupby(strata_cols, dropna=False)]
    rng = pd.Series(range(len(groups))).sample(frac=1.0, random_state=seed).tolist()
    groups = [groups[i] for i in rng]

    picked, depth = [], 0
    while len(picked) < n:
        drew = False
        for g in groups:
            if depth < len(g):
                picked.append(g.iloc[depth])
                drew = True
                if len(picked) == n:
                    break
        if not drew:
            break
        depth += 1
    return pd.DataFrame(picked)


def sample_rows(shorts: pd.DataFrame, db: pd.DataFrame, n: int) -> pd.DataFrame:
    df = shorts.merge(
        db[["video_id", "predicted_category", "confidence_score"]],
        on="video_id", how="left",
    )
    df["time_published"] = pd.to_datetime(df["time_published"], errors="coerce")
    df["has_description"] = df["description_source"].fillna("none").ne("none")
    df["period"] = df["time_published"].map(period_bucket)

    with_desc = df[df["has_description"]]
    without = df[~df["has_description"]]
    n_with = min(n // 2, len(with_desc))
    n_without = n - n_with

    strata = ["period", "predicted_category"]
    out = pd.concat([
        round_robin_sample(with_desc, strata, n_with),
        round_robin_sample(without, strata, n_without),
    ]).sort_values("time_published").reset_index(drop=True)

    print(f"Sampled {len(out)} rows "
          f"({int(out['has_description'].sum())} with description / "
          f"{int((~out['has_description']).sum())} without)")
    print("\n  by period:")
    print("   " + out["period"].value_counts().sort_index().to_string().replace("\n", "\n   "))
    print("\n  by DistilBERT predicted class:")
    print("   " + out["predicted_category"].value_counts().to_string().replace("\n", "\n   "))
    return out


def run_gemini_variants(sample: pd.DataFrame, model: str, shots: int,
                        workers: int) -> dict[str, pd.Series]:
    fewshot = build_fewshot_block(DEFAULT_TRAIN, shots)
    print(f"\nFew-shot: {shots} examples/class ({fewshot.count('→')} total)")
    client = make_client()
    preds: dict[str, pd.Series] = {}
    GEM_DIR.mkdir(parents=True, exist_ok=True)

    for v in VARIANTS:
        print(f"\n--- Gemini on text_{v} ({len(sample)} rows) ---")
        t0 = time.time()
        out = gemini_run(sample, client, model, fewshot, workers,
                         text_col=f"text_{v}", input_desc=INPUT_DESC[v])
        print(f"    done in {time.time() - t0:.0f}s "
              f"({(out['gemini_category'] == 'ERROR').sum()} errors)")
        path = GEM_DIR / f"shorts_gemini_{v}.csv"
        out.to_csv(path, index=False)
        print(f"    saved: {path}")
        preds[v] = out.set_index("video_id")["gemini_category"]
    return preds


def build_review(sample: pd.DataFrame, gemini_desc: pd.Series | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (review sheet with anonymised suggestions, key mapping)."""
    rev = sample.copy()
    rev["distilbert_pred"] = rev["predicted_category"]
    rev["gemini_pred"] = (rev["video_id"].map(gemini_desc)
                          if gemini_desc is not None else pd.NA)

    # Per-row coin flip decides which model lands in column A.
    flip = pd.Series(range(len(rev))).sample(frac=1.0, random_state=SEED).values % 2
    rev["_db_is_a"] = flip.astype(bool)
    rev["suggestion_a"] = rev["distilbert_pred"].where(rev["_db_is_a"], rev["gemini_pred"])
    rev["suggestion_b"] = rev["gemini_pred"].where(rev["_db_is_a"], rev["distilbert_pred"])
    rev["models_agree"] = rev["distilbert_pred"] == rev["gemini_pred"]
    rev["CORRECT_LABEL"] = ""

    key = rev[["video_id", "distilbert_pred", "gemini_pred", "_db_is_a",
               "confidence_score"]].rename(columns={"_db_is_a": "distilbert_in_col_a"})
    return rev[REVIEW_COLS], key


def build_blind(shorts: pd.DataFrame, db: pd.DataFrame, source_review: Path,
                n: int, frac_no_desc: float = 0.7) -> pd.DataFrame:
    """
    Re-label sheet drawn from rows that were ALREADY labelled in the anchored
    round, with the suggestions removed.

    Same rows on purpose: it makes the anchored-vs-blind difference measurable
    on identical items, which is the cleanest read on how much showing the
    models' answers moved the labels. Weighted toward no-description rows,
    where the anchored gold is circular — the labeller had only the title there,
    which is exactly what the title-only model had.
    """
    if not source_review.exists():
        sys.exit(f"ERROR: {source_review} not found — run the anchored round first")
    prev = pd.read_csv(source_review)
    prev = prev[prev["CORRECT_LABEL"].notna()
                & (prev["CORRECT_LABEL"].astype(str).str.strip() != "")]
    if prev.empty:
        sys.exit(f"ERROR: no labelled rows in {source_review.name} to re-label")

    df = shorts[shorts["video_id"].isin(prev["video_id"])].merge(
        db[["video_id", "predicted_category"]], on="video_id", how="left")
    df["time_published"] = pd.to_datetime(df["time_published"], errors="coerce")
    df["has_description"] = df["description_source"].fillna("none").ne("none")
    df["period"] = df["time_published"].map(period_bucket)

    n_no = min(int(round(n * frac_no_desc)), int((~df["has_description"]).sum()))
    n_yes = min(n - n_no, int(df["has_description"].sum()))
    strata = ["period", "predicted_category"]
    out = pd.concat([
        round_robin_sample(df[~df["has_description"]], strata, n_no, seed=SEED + 1),
        round_robin_sample(df[df["has_description"]], strata, n_yes, seed=SEED + 1),
    ]).sort_values("time_published").reset_index(drop=True)

    out["UNSURE"] = ""
    out["CORRECT_LABEL"] = ""
    print(f"Blind round: {len(out)} rows to re-label "
          f"({n_no} without description, {n_yes} with) — all previously labelled")
    return out[BLIND_COLS]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--shorts", type=Path, default=SHORTS_CSV)
    p.add_argument("--distilbert", type=Path, default=DB_DIR / "shorts_distilbert_desc.csv",
                   help="DistilBERT predictions used for stratification + suggestions")
    p.add_argument("--n", type=int, default=120, help="rows to label (default: 120)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-gemini", action="store_true",
                   help="sample only — no API calls (suggestion columns stay blank)")
    p.add_argument("--blind", action="store_true",
                   help="build the blind re-label round instead: no suggestions shown, "
                        "rows drawn from the already-labelled set, label from the video")
    p.add_argument("--source-review", type=Path, default=OUT_DIR / "shorts_review.csv",
                   help="--blind only: the anchored round to re-label from")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    for f in (args.shorts, args.distilbert):
        if not f.exists():
            sys.exit(f"ERROR: missing {f}\n  (run build_shorts_dataset.py / distilbert_infer.py first)")

    shorts = pd.read_csv(args.shorts)
    db = pd.read_csv(args.distilbert)

    if args.blind:
        out_path = args.out or OUT_DIR / "shorts_blind_review.csv"
        blind = build_blind(shorts, db, args.source_review,
                            args.n if args.n != 120 else 40)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        blind.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\nSaved blind sheet: {out_path}")
        print("\nNEXT: for each row, OPEN video_url and watch the short, then fill "
              "CORRECT_LABEL from what the video is actually about.")
        print("      Put any character in UNSURE if it is still ambiguous after watching.")
        print("      Do NOT consult the previous sheet — the point is an independent label.")
        print("      Then: python scripts/eval_shorts.py")
        return

    args.out = args.out or OUT_DIR / "shorts_review.csv"
    sample = sample_rows(shorts, db, args.n)

    gemini_desc = None
    if not args.skip_gemini:
        preds = run_gemini_variants(sample, args.model, args.shots, args.workers)
        gemini_desc = preds["desc"]

    review, key = build_review(sample, gemini_desc)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(args.out, index=False, encoding="utf-8-sig")
    key_path = args.out.with_name(args.out.stem + "_key.csv")
    key.to_csv(key_path, index=False)

    print(f"\nSaved review sheet: {args.out}   ({len(review)} rows to label)")
    print(f"Saved answer key  : {key_path}   (which column is which model)")
    if gemini_desc is not None:
        print(f"Models agree on {int(review['models_agree'].sum())}/{len(review)} rows "
              f"({review['models_agree'].mean():.1%})")
    print(f"\nNEXT: fill the CORRECT_LABEL column in {args.out.name}, "
          f"then run `python scripts/eval_shorts.py`")
    print(f"      (label definitions: data/shorts/REVIEW_INSTRUCTIONS.md)")


if __name__ == "__main__":
    main()
