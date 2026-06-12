"""
Keyword-based splitter for the post-2026 source `International News`.

Why this exists
---------------
The 2026/01+ source taxonomy introduced `International News` as a new
ContentCategoryName, consolidating samples that previously would have been
labeled `Africa`, `Middle East`, or (US-foreign-policy portion of) `Americas`.
Per the diagnostic in `diagnose_schema_drift.py`, the model splits these
samples roughly 58% International Relations / 24% US Relations / 8% Tech and
Business / small residual. The mixed result is unavoidable because the
single source label maps to multiple target classes.

Strategy
--------
Two-layer routing for any row with ContentCategoryName == 'International News':

  (1) If the existing model predicts a non-{US Relations, International
      Relations} target (e.g., Tech and Business for Fed/Nvidia, Military for
      defense, Environment for climate), keep the model's prediction
      unconditionally. The model has identified a specific topic; its choice
      is more informative than a default fallback even when confidence is low.

  (2) Otherwise (model picked US/IR or no prediction available), decide
      between `US Relations` and `International Relations` via keyword rules:
      if the title features a US-government actor (Trump, Pentagon, State
      Department, "US Threatens", "US-Led", etc.) → `US Relations`.
      Otherwise → `International Relations`.

Per the target schema in CLAUDE.md, monetary terms (Fed, Powell, interest
rate) deliberately do NOT trigger US Relations — those route to Tech and
Business via layer (1).

Usage
-----
As a library:
    from international_news_splitter import route_row, route_dataframe

As a CLI (validates against post-2026 data in the Excel):
    python scripts/international_news_splitter.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
XLSX = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
OUT_DIR = PROJECT_ROOT / "scripts" / "diagnosis_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFF = pd.Timestamp("2026-01-01")

# --- US-actor patterns ---------------------------------------------------
# Title features one of these → story is about a US actor → US Relations.
# Deliberately EXCLUDES monetary terms (Fed/Powell/rates) so those route
# through layer (1) to Tech and Business per the target schema.
US_ACTOR_PATTERNS = [
    # Executive branch & officials
    r"\bTrump\b", r"\bBiden\b", r"\bObama\b",
    r"\bWhite House\b", r"\bOval Office\b",
    r"\bUS President\b", r"\bUS Vice President\b",
    r"\bUS Secretary\b", r"\bUS Ambassador\b",
    r"\bSecretary of State\b", r"\bSecretary of Defense\b",
    r"\bTreasury Secretary\b",
    # Departments / agencies
    r"\bState Department\b", r"\bPentagon\b", r"\bUS Treasury\b",
    r"\bCIA\b", r"\bFBI\b", r"\bNSA\b", r"\bDOJ\b",
    r"\bDepartment of Defense\b", r"\bDepartment of State\b",
    # Legislative
    r"\bUS Congress\b", r"\bUS Senate\b", r"\bUS House\b",
    r"\bCapitol Hill\b",
    r"\bHouse Republicans\b", r"\bHouse Democrats\b",
    r"\bSenate Republicans\b", r"\bSenate Democrats\b",
    # US military as actor (not weapons systems — those go to Military class)
    r"\bUS Navy\b", r"\bUS Army\b", r"\bUS Air Force\b", r"\bUS Marines\b",
    r"\bUS military\b", r"\bUS forces\b", r"\bUS troops\b",
    # Action constructions where US is the subject (headline-case verbs)
    r"\bUS (?:Warns|Says|Stands|Could|Will|Plans|Announces|Sanctions|Imposes|"
    r"Bans|Orders|Hits|Holds|Deploys|Sends|Calls|Keeps|Threatens|Backs|Cuts|"
    r"Lifts|Tightens|Tells|Pressures|Confronts|Lashes|Targets|Drops|Strikes|"
    r"Pushes|Pulls|Urges|Slaps|Sets|Signs|Rejects|Approves|Halts|Blocks)\b",
    # Lowercase variants (some titles use sentence case)
    r"\bUS (?:warns|says|stands|could|will|plans|announces|sanctions|imposes|"
    r"bans|orders|hits|holds|deploys|sends|calls|keeps|threatens|backs|cuts|"
    r"lifts|tightens|tells|pressures|confronts|lashes|targets|drops|strikes|"
    r"pushes|pulls|urges|slaps|sets|signs|rejects|approves|halts|blocks)\b",
    # Adjectival "US-led" / "US-backed" constructions
    r"\bUS-[Ll]ed\b", r"\bUS-[Bb]acked\b", r"\bUS-[Bb]rokered\b",
    # Metonyms
    r"\bWashington\b",
    r"\bVoice of America\b",
]
US_ACTOR_REGEX = re.compile("|".join(US_ACTOR_PATTERNS))


def has_us_actor(title: str) -> bool:
    """True if title contains a US-government-actor token."""
    if not isinstance(title, str):
        return False
    return bool(US_ACTOR_REGEX.search(title))


def route_for_training(title: str) -> tuple[str, str]:
    """
    Keyword-only routing for training-data ground truth generation.

    Unlike `route_row()`, this function has no dependency on a model prediction
    (which would create a circular dependency during training). Layer 1 of the
    two-layer strategy is omitted — only keyword routing is applied.

    Consequence: the ~10% of International News samples that the deployed model
    routes to Tech/Business/Military/Environment via layer 1 will instead land
    in US Relations or International Relations here. This is an acceptable
    approximation for ground-truth labeling during retraining.

    Returns: (target_category, reason)
    """
    if has_us_actor(title):
        return "US Relations", "us_actor_in_title"
    return "International Relations", "default_intl"


def route_row(
    title: str,
    model_pred: str | None,
    model_conf: float | None = None,
) -> tuple[str, str]:
    """
    Decide the routed category for one International News sample.

    Returns: (routed_category, reason)
    """
    # Layer 1: trust the model unconditionally for non-US/IR classes.
    # The model has identified a specific topic (Tech/Business, Military,
    # Environment, etc.) — keep it even at low confidence, since the
    # fallback (default International Relations) is less informative.
    if (model_pred is not None
            and model_pred not in ("US Relations", "International Relations")):
        conf_str = f" (conf={model_conf:.2f})" if model_conf is not None else ""
        return model_pred, f"model_kept{conf_str}"

    # Layer 2: keyword routing between US Relations and International Relations
    if has_us_actor(title):
        return "US Relations", "us_actor_in_title"
    return "International Relations", "default_intl"


def route_dataframe(
    df: pd.DataFrame,
    source_col: str = "ContentCategoryName",
    title_col: str = "video_title",
    pred_col: str = "predicted_category",
    conf_col: str = "confidence_score",
    target_source: str = "International News",
) -> pd.DataFrame:
    """
    Apply the splitter only to rows where source_col == target_source.
    Other rows keep their original predicted_category as routed_category.
    """
    df = df.copy()
    df["routed_category"] = df[pred_col] if pred_col in df.columns else None
    df["routing_reason"] = "not_international_news"

    mask = df[source_col] == target_source
    for idx in df.index[mask]:
        title = df.at[idx, title_col]
        pred = df.at[idx, pred_col] if pred_col in df.columns else None
        conf = df.at[idx, conf_col] if conf_col in df.columns else None
        routed, reason = route_row(title, pred, conf)
        df.at[idx, "routed_category"] = routed
        df.at[idx, "routing_reason"] = reason

    return df


# --- CLI / validation ---------------------------------------------------


def _validate():
    print("Loading newcategory sheet ...")
    df = pd.read_excel(XLSX, sheet_name="newcategory")
    df["time_published"] = pd.to_datetime(df["time_published"], errors="coerce")
    post = df[df["time_published"] >= CUTOFF].copy()
    intl = post[post["ContentCategoryName"] == "International News"].copy()
    print(f"Post-2026 International News samples: {len(intl)}")

    routed = route_dataframe(intl)

    print("\n=== Routed category distribution ===")
    print(routed["routed_category"].value_counts())
    print("\n=== Routing reason distribution ===")
    print(routed["routing_reason"].value_counts())

    print("\n=== Before (model) vs After (routed) ===")
    cmp = pd.crosstab(
        routed["predicted_category"], routed["routed_category"],
        margins=True, margins_name="TOTAL",
    )
    print(cmp)

    print("\n=== Samples where splitter overrode the model ===")
    diff = routed[routed["predicted_category"] != routed["routed_category"]]
    print(f"Changed: {len(diff)} of {len(routed)}")
    if not diff.empty:
        show = diff[["video_title", "predicted_category", "confidence_score",
                     "routed_category", "routing_reason"]].copy()
        show["video_title"] = show["video_title"].str.slice(0, 90)
        print(show.to_string(index=False))

    out_path = OUT_DIR / "international_news_routed.csv"
    routed[["time_published", "video_title", "ContentCategoryName",
            "predicted_category", "confidence_score",
            "routed_category", "routing_reason"]].to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    _validate()
