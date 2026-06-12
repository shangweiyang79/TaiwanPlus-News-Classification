"""
Schema drift diagnostic for 2026/01+ news data.

Uses existing model predictions in the `newcategory` sheet — no inference.

Answers:
1. How does the existing model classify the new `International News` source label?
2. How does it classify the now-narrowed `Asia-Pacific` and `Americas`?
3. Does the model put US Fed / economy news into `Tech and Business`?
4. What's the implied mapping from new source schema -> existing target schema?

Run: python scripts/diagnose_schema_drift.py
Output: console summary + scripts/diagnosis_output/*.csv
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
XLSX = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
OUT_DIR = PROJECT_ROOT / "scripts" / "diagnosis_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFF = pd.Timestamp("2026-01-01")
FOCUS_SOURCES = ["International News", "Asia-Pacific", "Americas"]
FED_PATTERN = (
    r"(?i)\bfed\b|federal reserve|interest rate|inflation|monetary|"
    r"\bcpi\b|\bgdp\b|recession|powell|treasury yield|rate cut|rate hike"
)


def load_data() -> pd.DataFrame:
    df = pd.read_excel(XLSX, sheet_name="newcategory")
    df["time_published"] = pd.to_datetime(df["time_published"], errors="coerce")
    return df


def split_periods(df: pd.DataFrame):
    pre = df[df["time_published"] < CUTOFF].copy()
    post = df[df["time_published"] >= CUTOFF].copy()
    print(f"Pre-2026 rows: {len(pre)}   Post-2026 rows: {len(post)}")
    return pre, post


def source_distribution(pre, post):
    print("\n=== Source ContentCategoryName distribution: pre vs post 2026-01 ===")
    a = pre["ContentCategoryName"].value_counts()
    b = post["ContentCategoryName"].value_counts()
    cmp = pd.concat([a, b], axis=1, keys=["pre_2026", "post_2026"]).fillna(0)
    cmp["delta"] = cmp["post_2026"] - cmp["pre_2026"]
    cmp = cmp.sort_values("post_2026", ascending=False)
    print(cmp.head(30))
    cmp.to_csv(OUT_DIR / "source_dist_pre_vs_post.csv")


def crosstab(post: pd.DataFrame):
    print("\n=== Cross-tab: post-2026 source x predicted_category ===")
    ct = pd.crosstab(
        post["ContentCategoryName"], post["predicted_category"],
        margins=True, margins_name="TOTAL",
    )
    print(ct)
    ct.to_csv(OUT_DIR / "crosstab_post2026_source_vs_pred.csv")

    print("\n=== Same cross-tab, normalized by source row ===")
    ctn = pd.crosstab(
        post["ContentCategoryName"], post["predicted_category"],
        normalize="index",
    ).round(3)
    print(ctn)
    ctn.to_csv(OUT_DIR / "crosstab_post2026_normalized.csv")


def focus(post: pd.DataFrame, source: str):
    sub = post[post["ContentCategoryName"] == source]
    print(f"\n=== Focus: {source!r} (post-2026, n={len(sub)}) ===")
    if sub.empty:
        print("  no samples")
        return
    dist = sub["predicted_category"].value_counts(normalize=True).round(3)
    print(dist.to_string())
    print(f"  mean confidence: {sub['confidence_score'].mean():.3f}")
    print(f"  median confidence: {sub['confidence_score'].median():.3f}")

    print("\n  Top-confidence examples per predicted class (up to 5):")
    for cls in sub["predicted_category"].value_counts().index[:6]:
        ex = (sub[sub["predicted_category"] == cls]
              .nlargest(5, "confidence_score")
              [["video_title", "confidence_score"]])
        print(f"\n    -> {cls}")
        for _, r in ex.iterrows():
            t = str(r["video_title"])[:110]
            print(f"      [{r['confidence_score']:.2f}] {t}")

    safe_name = source.replace(" ", "_").replace("-", "_")
    sub.to_csv(OUT_DIR / f"focus_{safe_name}.csv", index=False)


def fed_check(post: pd.DataFrame):
    sub = post[post["video_title"].fillna("").str.contains(FED_PATTERN, regex=True)]
    print(f"\n=== Fed / US economy keyword check (post-2026, n={len(sub)}) ===")
    if sub.empty:
        print("  no matches")
        return
    print("  predicted_category distribution:")
    print(sub["predicted_category"].value_counts())
    print("  source ContentCategoryName distribution:")
    print(sub["ContentCategoryName"].value_counts())
    sub[["time_published", "video_title", "ContentCategoryName",
         "predicted_category", "confidence_score", "top_3_predictions"]]\
        .to_csv(OUT_DIR / "fed_economy_samples.csv", index=False)


def low_confidence(post: pd.DataFrame):
    sub = post[post["confidence_score"] < 0.50]
    print(f"\n=== Low confidence (<0.50) post-2026 samples: {len(sub)} ===")
    if not sub.empty:
        print("  source distribution:")
        print(sub["ContentCategoryName"].value_counts().head(10))
        print("  predicted distribution:")
        print(sub["predicted_category"].value_counts().head(10))
    sub.to_csv(OUT_DIR / "low_confidence.csv", index=False)


def main():
    print(f"Loading {XLSX.name} ...")
    df = load_data()
    print(f"Total rows in `newcategory`: {len(df)}")

    pre, post = split_periods(df)
    source_distribution(pre, post)
    crosstab(post)
    for s in FOCUS_SOURCES:
        focus(post, s)
    fed_check(post)
    low_confidence(post)

    print(f"\nAll outputs in: {OUT_DIR}")


if __name__ == "__main__":
    main()
