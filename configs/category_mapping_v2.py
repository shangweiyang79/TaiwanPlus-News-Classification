"""
Source → target category mapping (versioned).

v1 (2024/07 – 2025/12): mirrors `recategorize_data()` in
    news_classification_model.ipynb cell 3.

v2 (2026/01 onwards): extends v1 with new source categories introduced in the
    TaiwanPlus taxonomy refresh. The new `International News` source maps to a
    SPLIT marker — the actual target is decided by `international_news_splitter`
    (keyword + model-pred two-layer logic).

Use `route_to_target()` (per row) or `apply_mapping()` (whole DataFrame). Both
auto-select v1/v2 based on `time_published` per row.

Importable from anywhere in the project:
    from configs.category_mapping_v2 import (
        CATEGORY_MAPPING_V1, CATEGORY_MAPPING_V2,
        route_to_target, apply_mapping,
    )
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# Make the splitter importable regardless of where this module is called from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))
from international_news_splitter import route_row as _split_row  # type: ignore  # noqa: E402

V2_CUTOFF = pd.Timestamp("2026-01-01")

# Sentinel: when a v2 source needs splitter logic instead of a direct target.
SPLIT_INTL_NEWS = "__SPLIT_INTL_NEWS__"

# Display-layer rename. The model's internal class names (in label_encoder.pkl)
# stay unchanged — these only affect user-facing labels. Applied via
# `to_display_label()` as a post-processing step.
#
# Rationale: `Tech and Business` is the bucket for all economic content
# (Economy + Business + Technology sources). The name is misleading — a Fed
# rate decision routed there looks like a misclassification when it is
# actually the documented mapping. Renaming to `Business and Economy` makes
# the scope obvious to downstream readers.
DISPLAY_RELABEL: dict[str, str] = {
    "Tech and Business": "Business and Economy",
}


def to_display_label(internal_name: Optional[str]) -> Optional[str]:
    """Map internal target class to user-facing display name. Pass-through for unmapped."""
    if internal_name is None:
        return None
    return DISPLAY_RELABEL.get(internal_name, internal_name)

# --- v1: 2024/07 – 2025/12 ----------------------------------------------
# Mirrors news_classification_model.ipynb cell 3. Unmapped sources → 'Others'.
CATEGORY_MAPPING_V1: dict[str, str] = {
    # Politics
    "Politics": "Politics",
    # Business / Tech / Economy (note: this bucket also covers macroeconomy)
    "Economy": "Tech and Business",
    "Business": "Tech and Business",
    "Technology and Science": "Tech and Business",
    # International / regional
    "Asia-Pacific": "International Relations",
    "Europe": "International Relations",
    "Middle East": "International Relations",
    "War in Ukraine": "International Relations",
    "Africa": "International Relations",
    "Diplomacy": "International Relations",
    "Special Report": "International Relations",
    # US-centric
    "Americas": "US Relations",
    "Taiwan-U.S. Relations": "US Relations",  # v1 punctuation
    # China-centric
    "China": "China Relations",
    "Hong Kong": "China Relations",
    "Taiwan-China Relations": "China Relations",
    # Military
    "Military": "Military",
    # Environment & climate
    "Climate and Natural Disasters": "Environment and Climate",
    "Environment": "Environment and Climate",
    "Animals": "Environment and Climate",
    "Powering Taiwan": "Environment and Climate",
    # Social & rights
    "Labor Affairs": "Social and Rights",
    "Human Rights": "Social and Rights",
    "Public Policy": "Social and Rights",
    "Education": "Social and Rights",
    "Crime": "Social and Rights",
    "Health": "Social and Rights",
    "LGBTQ": "Social and Rights",
    "Indigenous Issues": "Social and Rights",
    "COVID-19": "Social and Rights",
    # Culture & lifestyle
    "Arts and Entertainment": "Culture and Lifestyle",
    "Travel and Food": "Culture and Lifestyle",
    "Taiwan Culture": "Culture and Lifestyle",
    "Sports": "Culture and Lifestyle",
}

# --- v2: 2026/01 onwards ------------------------------------------------
# Superset of v1 — extends with new source categories. Same target schema (10
# classes). Note: v1 entries are still valid because some legacy data may
# carry v1 spellings (e.g., "Taiwan-U.S. Relations" with dots).
CATEGORY_MAPPING_V2: dict[str, str] = {
    **CATEGORY_MAPPING_V1,
    # Taxonomy rename: dots removed
    "Taiwan-US Relations": "US Relations",
    # Routing decision per CLAUDE.md tie-breaking rule #3
    "US-China Relations": "US Relations",
    # Trade as political instrument (Trump-driven) → US Relations
    "Taiwan-US Trade and Tariffs": "US Relations",
    # US politics insider segment
    "DC Insiders": "US Relations",
    # Generic world news bucket
    "World News": "International Relations",
    # Show-segment containers / promotional buckets
    "Zoom In Zoom Out": "Others",
    "Year of the Horse": "Others",
    "Just In": "Others",
    "Correspondents": "Others",
    "News Shows": "Others",
    "Taiwan News": "Others",
    "Transportation": "Others",  # was unmapped in v1 → already fell to Others
    "Other": "Others",
    "Others": "Others",  # in case the source itself is already labeled 'Others'
    # Special: needs splitter
    "International News": SPLIT_INTL_NEWS,
}


def get_mapping(date: Optional[pd.Timestamp] = None) -> dict[str, str]:
    """Pick v1 or v2 mapping by date. NaN/None defaults to v2 (the superset)."""
    if date is None or pd.isna(date):
        return CATEGORY_MAPPING_V2
    if date >= V2_CUTOFF:
        return CATEGORY_MAPPING_V2
    return CATEGORY_MAPPING_V1


def route_to_target(
    source_category: Optional[str],
    date: Optional[pd.Timestamp] = None,
    title: str = "",
    model_pred: Optional[str] = None,
    model_conf: Optional[float] = None,
) -> str:
    """
    Map one row's source category to one of the 10 target classes.

    For `International News` (v2 only), delegates to the keyword + model-pred
    splitter in `scripts/international_news_splitter.py`.

    Args:
        source_category: value from ContentCategoryName.
        date: time_published (selects v1 vs v2 mapping).
        title: video_title — required for International News splitting.
        model_pred: existing model prediction — required for International
            News splitting.
        model_conf: model confidence (used only for reporting in splitter).

    Returns:
        One of the 10 target class names, or 'Others' for unmapped sources.
    """
    if source_category is None or (isinstance(source_category, float)
                                   and pd.isna(source_category)):
        return "Others"

    mapping = get_mapping(date)
    target = mapping.get(source_category, "Others")

    if target == SPLIT_INTL_NEWS:
        routed, _reason = _split_row(title, model_pred, model_conf)
        return routed

    return target


def apply_mapping(
    df: pd.DataFrame,
    source_col: str = "ContentCategoryName",
    date_col: str = "time_published",
    title_col: str = "video_title",
    pred_col: str = "predicted_category",
    conf_col: str = "confidence_score",
    target_col: str = "mapped_category",
) -> pd.DataFrame:
    """
    Apply the version-aware mapping across a whole DataFrame.

    Adds two columns:
        - `target_col` (default 'mapped_category'): the final 10-class label
        - f'{target_col}_source': 'v1' / 'v2' / 'split' (audit trail)
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    has_title = title_col in df.columns
    has_pred = pred_col in df.columns
    has_conf = conf_col in df.columns

    mapped, src = [], []
    for row in df.itertuples(index=False):
        row_d = row._asdict()
        date = row_d.get(date_col)
        source = row_d.get(source_col)
        title = row_d.get(title_col, "") if has_title else ""
        pred = row_d.get(pred_col) if has_pred else None
        conf = row_d.get(conf_col) if has_conf else None

        mapping = get_mapping(date)
        raw_target = mapping.get(source, "Others") if isinstance(source, str) else "Others"

        if raw_target == SPLIT_INTL_NEWS:
            routed, _ = _split_row(title, pred, conf)
            mapped.append(routed)
            src.append("split")
        else:
            mapped.append(raw_target)
            src.append("v2" if mapping is CATEGORY_MAPPING_V2 else "v1")

    df[target_col] = mapped
    df[f"{target_col}_source"] = src
    return df


# --- Sanity check on coverage --------------------------------------------


def unmapped_sources(observed_sources: list[str], version: str = "v2") -> list[str]:
    """Return source categories present in `observed_sources` but missing from the chosen mapping."""
    mapping = CATEGORY_MAPPING_V2 if version == "v2" else CATEGORY_MAPPING_V1
    return sorted({s for s in observed_sources if s and s not in mapping})


# --- CLI / validation ---------------------------------------------------


def _validate():
    print(f"v1 entries: {len(CATEGORY_MAPPING_V1)}   v2 entries: {len(CATEGORY_MAPPING_V2)}")

    xlsx = _PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
    print(f"Loading {xlsx.name} (newcategory sheet) ...")
    df = pd.read_excel(xlsx, sheet_name="newcategory")
    df["time_published"] = pd.to_datetime(df["time_published"], errors="coerce")
    print(f"Total rows: {len(df)}")

    # 1. Coverage check
    observed = df["ContentCategoryName"].dropna().unique().tolist()
    missing_v2 = unmapped_sources(observed, "v2")
    print(f"\nObserved unique sources: {len(observed)}")
    if missing_v2:
        print(f"  Unmapped in v2 (will fall to 'Others'): {missing_v2}")
    else:
        print("  All observed sources covered by v2 mapping.")

    # 2. Apply mapping
    print("\nApplying mapping ...")
    out = apply_mapping(df)

    # 3. Distribution of mapped vs existing 'new_category' (training-time target)
    print("\n=== Mapped target distribution (all rows) ===")
    print(out["mapped_category"].value_counts())

    print("\n=== Mapping source breakdown (v1 / v2 / split) ===")
    print(out["mapped_category_source"].value_counts())

    # 4. v1 mapping should exactly match the legacy 'new_category' for pre-2026
    pre = out[out["time_published"] < V2_CUTOFF]
    if "new_category" in pre.columns:
        agree = (pre["mapped_category"] == pre["new_category"]).sum()
        total = pre["new_category"].notna().sum()
        print(f"\nPre-2026 agreement with legacy `new_category`: {agree}/{total} "
              f"({agree / total * 100:.1f}%)")
        disagree = pre[(pre["mapped_category"] != pre["new_category"])
                       & pre["new_category"].notna()]
        if not disagree.empty:
            print("  Disagreements (sample):")
            print(disagree[["ContentCategoryName", "new_category",
                            "mapped_category"]].head(20).to_string(index=False))

    # 5. Post-2026 breakdown for the new sources specifically
    post = out[out["time_published"] >= V2_CUTOFF]
    print(f"\n=== Post-2026 mapping for newly introduced sources ===")
    new_sources = [
        "International News", "Taiwan-US Relations", "US-China Relations",
        "Taiwan-US Trade and Tariffs", "DC Insiders", "Zoom In Zoom Out",
        "Year of the Horse", "Just In", "Other", "World News",
    ]
    for s in new_sources:
        sub = post[post["ContentCategoryName"] == s]
        if sub.empty:
            continue
        dist = sub["mapped_category"].value_counts().to_dict()
        print(f"  {s} (n={len(sub)}): {dist}")

    out_path = _PROJECT_ROOT / "scripts" / "diagnosis_output" / "v2_mapping_applied.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out[["time_published", "video_title", "ContentCategoryName",
         "predicted_category", "confidence_score",
         "mapped_category", "mapped_category_source"]].to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    _validate()
