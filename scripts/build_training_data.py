"""
Build train / val / test splits for model retraining.

Data source: data/2024-2026新聞YT list.xlsx, sheet `video_report_TaiwanPlusNews_V_v`
Target labels: configs/category_mapping_v2.apply_mapping() in training mode
                (International News uses keyword-only splitter, no model dependency)

Split strategy (time-based, not random):
    Train : 2024/07/01 – 2025/06/30   (schema v1)
    Val   : 2025/07/01 – 2025/12/31   (schema v1)
    Test  : 2026/01/01 – latest        (schema v2 — measures schema-drift impact)

NaN handling: rows with missing ContentCategoryName are dropped entirely.

Output: data/splits/{train,val,test}.csv
        data/splits/split_summary.txt

Usage:
    python scripts/build_training_data.py            # default paths
    python scripts/build_training_data.py --dry-run  # stats only, no files written
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from configs.category_mapping_v2 import (  # type: ignore  # noqa: E402
    SPLIT_INTL_NEWS,
    V2_CUTOFF,
    get_mapping,
    to_display_label,
)
from international_news_splitter import route_for_training  # noqa: E402

XLSX = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
OUT_DIR = PROJECT_ROOT / "data" / "splits"

TRAIN_START = pd.Timestamp("2024-07-01")
VAL_START   = pd.Timestamp("2025-11-01")
TEST_START  = V2_CUTOFF  # 2026-01-01

KEEP_COLS = [
    "video_id", "time_published", "video_title", "Tag",
    "ContentCategoryName", "target_category",
]


def route_training(source: str | None, date: pd.Timestamp, title: str) -> str | None:
    """
    Map one row to a training target label.

    Differences from the inference-time `route_to_target()`:
      - `International News` uses keyword-only routing (no model_pred arg)
      - returns None for unmapped/NaN source so caller can drop the row
    """
    if source is None or (isinstance(source, float) and pd.isna(source)):
        return None

    mapping = get_mapping(date)
    raw = mapping.get(source)
    if raw is None:
        return None  # genuinely unknown source → caller drops

    if raw == SPLIT_INTL_NEWS:
        target, _ = route_for_training(title)
        return target

    return raw


def load_raw() -> pd.DataFrame:
    print(f"Loading {XLSX.name} ...")
    df = pd.read_excel(XLSX, sheet_name="video_report_TaiwanPlusNews_V_v")
    df["time_published"] = pd.to_datetime(df["time_published"], errors="coerce")
    print(f"  Raw rows: {len(df)}")
    return df


def filter_and_label(df: pd.DataFrame) -> pd.DataFrame:
    # Restrict to the period covered by training data onwards
    df = df[df["time_published"] >= TRAIN_START].copy()
    print(f"  After start-date filter (>= {TRAIN_START.date()}): {len(df)}")

    # Drop missing titles or tags
    before = len(df)
    df = df[df["video_title"].notna() & (df["video_title"].str.strip() != "")]
    dropped_title = before - len(df)

    # Apply mapping
    df["target_category"] = [
        route_training(
            row.ContentCategoryName,
            row.time_published,
            str(row.video_title) if pd.notna(row.video_title) else "",
        )
        for row in df.itertuples(index=False)
    ]

    # Drop rows with no valid target (NaN source or unknown source)
    before = len(df)
    df = df[df["target_category"].notna()].copy()
    dropped_nan = before - len(df)

    print(f"  Dropped {dropped_title} missing-title rows")
    print(f"  Dropped {dropped_nan} NaN/unmapped-source rows")
    print(f"  Usable rows: {len(df)}")
    return df


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["time_published"] < VAL_START]
    val   = df[(df["time_published"] >= VAL_START) & (df["time_published"] < TEST_START)]
    # Exclude `Others` from test: it's a catch-all (show segments / unmapped
    # sources), not a semantic class. Train/Val naturally have no Others
    # (pre-2026 v1 mapping never produces it). Keeping Others in test only
    # would distort accuracy metrics — low-confidence signals are the right
    # proxy for "should be Others" at inference time.
    test  = df[(df["time_published"] >= TEST_START) & (df["target_category"] != "Others")]
    return train, val, test


def class_dist_str(df: pd.DataFrame) -> str:
    counts = df["target_category"].value_counts()
    lines = [f"  total: {len(df)}"]
    for cls, n in counts.items():
        display = to_display_label(cls)
        lines.append(f"    {display:<30} {n:>5}  ({n/len(df):.1%})")
    return "\n".join(lines)


def summary(train, val, test) -> str:
    lines = [
        "=" * 60,
        "TRAINING DATA SPLIT SUMMARY",
        "=" * 60,
        f"Train  ({TRAIN_START.date()} – {VAL_START.date() - pd.Timedelta(days=1)})",
        class_dist_str(train),
        "",
        f"Val    ({VAL_START.date()} – {TEST_START.date() - pd.Timedelta(days=1)})",
        class_dist_str(val),
        "",
        f"Test   ({TEST_START.date()} – latest, schema v2)",
        class_dist_str(test),
        "",
        "Class imbalance (train max/min ratio): "
        f"{train['target_category'].value_counts().iloc[0] / train['target_category'].value_counts().iloc[-1]:.1f}x",
        "=" * 60,
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="print stats only, do not write files")
    args = parser.parse_args()

    df = load_raw()
    df = filter_and_label(df)
    train, val, test = time_split(df)

    report = summary(train, val, test)
    print("\n" + report)

    # Sanity: each class should appear in train
    train_classes = set(train["target_category"].unique())
    val_only   = set(val["target_category"].unique()) - train_classes
    test_only  = set(test["target_category"].unique()) - train_classes
    if val_only:
        print(f"\nWARNING: classes in val but not train: {val_only}")
    if test_only:
        print(f"WARNING: classes in test but not train: {test_only}")

    if args.dry_run:
        print("\n[dry-run] No files written.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Keep only necessary columns (drop heavy metadata)
    out_cols = [c for c in KEEP_COLS if c in df.columns]

    for split_df, name in [(train, "train"), (val, "val"), (test, "test")]:
        path = OUT_DIR / f"{name}.csv"
        split_df[out_cols].to_csv(path, index=False)
        print(f"Saved {name}: {path}  ({len(split_df)} rows)")

    summary_path = OUT_DIR / "split_summary.txt"
    summary_path.write_text(report, encoding="utf-8")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
