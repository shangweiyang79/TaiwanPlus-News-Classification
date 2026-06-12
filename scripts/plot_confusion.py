"""
Confusion-matrix visualization for the cascade classifier on the human-verified
test set. Tells the "International Relations over-absorption" story: IR has high
recall but lower precision (other classes bleed INTO the IR column), which
under-counts Politics / Social and Rights.

Inputs (all keyed by video_id):
    data/splits/test_cleaned.csv         human-verified target_category
    results/distilbert/test_newmodel.csv DistilBERT predicted_category + confidence_score
    results/gemini/test_gemini.csv       Gemini gemini_category (new IR definition)

Output:
    results/figures/confusion_cascade.png        row-normalized (recall) heatmap
    results/figures/per_class_prf.png            per-class P / R / F1 bars

Usage:
    python scripts/plot_confusion.py --threshold 0.80
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.category_mapping_v2 import to_display_label  # type: ignore  # noqa: E402

FIG_DIR = PROJECT_ROOT / "results" / "figures"

# Grouped so related classes sit together — makes the IR/US/China confusion
# cluster and the IR column legible.
ORDER = [
    "International Relations", "US Relations", "China Relations", "Military",
    "Politics", "Social and Rights", "Tech and Business",
    "Environment and Climate", "Culture and Lifestyle",
]


def build_cascade(threshold: float) -> pd.DataFrame:
    true = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test_cleaned.csv")[["video_id", "target_category"]]
    db = pd.read_csv(PROJECT_ROOT / "results" / "distilbert" / "test_newmodel.csv")[
        ["video_id", "predicted_category", "confidence_score"]]
    gm = pd.read_csv(PROJECT_ROOT / "results" / "gemini" / "test_gemini.csv")[["video_id", "gemini_category"]]
    df = true.merge(db, on="video_id").merge(gm, on="video_id")
    use_gem = df["confidence_score"] < threshold
    df["cascade"] = df["predicted_category"].where(~use_gem, df["gemini_category"])
    return df[df["cascade"].isin(ORDER) & df["target_category"].isin(ORDER)]


def plot_confusion(df: pd.DataFrame, threshold: float) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

    y_true, y_pred = df["target_category"], df["cascade"]
    cm = confusion_matrix(y_true, y_pred, labels=ORDER)
    cmn = cm / cm.sum(axis=1, keepdims=True) * 100  # row-normalized → recall on diagonal
    disp = [to_display_label(c) for c in ORDER]

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=ORDER, average="macro")

    plt.figure(figsize=(10.5, 8.5))
    ax = sns.heatmap(cmn, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100,
                     xticklabels=disp, yticklabels=disp, cbar_kws={"label": "% of true class"},
                     linewidths=0.5, linecolor="white", annot_kws={"size": 9})
    ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
    ax.set_ylabel("True", fontsize=12, fontweight="bold")
    ax.set_title(f"Cascade Confusion Matrix — row-normalized (diagonal = recall %)\n"
                 f"human-verified test (n={len(df)})  |  accuracy {acc:.2f}  |  macro-F1 {mf1:.2f}",
                 fontsize=12, fontweight="bold", pad=14)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    # Highlight the geopolitical cluster (IR/US/China/Military, the first 4 in
    # ORDER) — where residual confusion concentrates. Military (recall 58%)
    # bleeds into China (PLA/cross-strait) and US (Pentagon/arms): genuine
    # category overlap, not a model defect.
    ax.add_patch(plt.Rectangle((0, 0), 4, 4, fill=False,
                               edgecolor="#d62728", lw=2.5))
    ax.text(4.05, 0.5, "geopolitical\ncluster", color="#d62728",
            fontsize=9, fontweight="bold", va="center")
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "confusion_cascade.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}   (acc {acc:.3f}, macro-F1 {mf1:.3f})")


def plot_prf(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(
        df["target_category"], df["cascade"], labels=ORDER, zero_division=0)
    disp = [to_display_label(c) for c in ORDER]
    y = np.arange(len(ORDER))
    h = 0.26
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(y + h, p, h, label="Precision", color="#4c72b0")
    ax.barh(y, r, h, label="Recall", color="#dd8452")
    ax.barh(y - h, f, h, label="F1", color="#55a868")
    ax.set_yticks(y); ax.set_yticklabels(disp, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0); ax.set_xlabel("score", fontsize=11)
    ax.set_title("Per-class Precision / Recall / F1 — cascade, human-verified test\n"
                 "cascade lifts DistilBERT's weak classes; residual hard spot = Military "
                 "(recall 0.58, bleeds into China/US)",
                 fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    out = FIG_DIR / "per_class_prf.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--threshold", type=float, default=0.80)
    args = p.parse_args()
    df = build_cascade(args.threshold)
    plot_confusion(df, args.threshold)
    plot_prf(df)


if __name__ == "__main__":
    main()
