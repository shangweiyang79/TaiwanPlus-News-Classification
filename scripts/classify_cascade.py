"""
Production entry point: cascade news classifier (DistilBERT -> Gemini).

Single command that takes a raw news CSV and returns final category labels:

    1. DistilBERT (local, fast, offline) scores every row + a confidence.
    2. Rows below --threshold confidence are routed to Gemini few-shot
       (the model is unsure; Gemini reasons about the primary actor).
    3. final_category = DistilBERT prediction where confident, else Gemini.

On the human-verified 2026 test set this reaches ~0.81 accuracy (vs ~0.75
DistilBERT-alone) while sending only ~40% of rows to the paid API at
threshold 0.80. Lower the threshold for less API spend (tau 0.70 ≈ 0.80 acc,
~26% routed).

This is the deployable path for GCP: package the DistilBERT model with this
script on Cloud Run / Vertex; only low-confidence calls hit the Gemini API.
Schema drift is handled by editing the prompt in gemini_classify.py — no
DistilBERT retraining required for most changes.

Setup
-----
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers google-genai python-dotenv pandas tqdm
    # GEMINI_API_KEY in .env (or environment)

Usage
-----
    python scripts/classify_cascade.py --input data/news_2606.csv
    python scripts/classify_cascade.py --input data/news.csv --threshold 0.70
    python scripts/classify_cascade.py --input data/news.csv --no-gemini   # DistilBERT only

Output columns (in results/cascade/<name>_cascade.csv):
    predicted_category        DistilBERT's pick
    confidence_score          DistilBERT top-1 softmax
    routed_to_gemini          True if confidence < threshold
    gemini_category           Gemini's pick (only for routed rows; else blank)
    final_category            the cascade decision (internal class name)
    final_category_display    user-facing label (Tech and Business -> Business and Economy)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from distilbert_infer import predict as distilbert_predict  # noqa: E402
from gemini_classify import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_TRAIN, build_fewshot_block, make_client, run as gemini_run,
)
from configs.category_mapping_v2 import to_display_label  # type: ignore  # noqa: E402

OUT_DIR = PROJECT_ROOT / "results" / "cascade"
EST_COST_PER_CALL = 0.001  # rough USD for gemini-2.5-flash at ~2.5k in / 80 out tokens


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, required=True, help="raw news CSV (needs video_title; Tag optional)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--threshold", type=float, default=0.80,
                   help="route rows below this DistilBERT confidence to Gemini "
                        "(default 0.80 = best accuracy; 0.70 = cheaper)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-gemini", action="store_true",
                   help="DistilBERT only (no API calls) — for offline / cost-free runs")
    p.add_argument("--text-col", default=None,
                   help="use this pre-assembled column as model input for BOTH stages "
                        "instead of video_title + Tag (e.g. text_desc for Shorts)")
    p.add_argument("--input-desc", default=None,
                   help="how to describe the input in the Gemini prompt "
                        "(default: 'title + tags')")
    args = p.parse_args()

    if not args.input.exists():
        sys.exit(f"ERROR: input not found: {args.input}")

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows from {args.input.name}")

    # --- Stage 1: DistilBERT (local) -------------------------------------
    t0 = time.time()
    df = distilbert_predict(df, text_col=args.text_col)  # adds predicted_category, confidence_score, top_3_predictions
    print(f"DistilBERT scored {len(df)} rows in {time.time()-t0:.0f}s "
          f"(mean conf {df['confidence_score'].mean():.3f})")

    df["routed_to_gemini"] = df["confidence_score"] < args.threshold
    df["gemini_category"] = pd.NA
    n_route = int(df["routed_to_gemini"].sum())
    print(f"Low-confidence (< {args.threshold}): {n_route} rows "
          f"({n_route/len(df):.1%}) -> would route to Gemini")

    # --- Stage 2: Gemini for low-confidence rows -------------------------
    use_gemini = not args.no_gemini and n_route > 0 and os.environ.get("GEMINI_API_KEY")
    if args.no_gemini:
        print("Gemini disabled (--no-gemini): final = DistilBERT for all rows.")
    elif n_route == 0:
        print("No low-confidence rows; no Gemini calls needed.")
    elif not os.environ.get("GEMINI_API_KEY"):
        print("WARNING: GEMINI_API_KEY not set — falling back to DistilBERT for all rows.")

    if use_gemini:
        print(f"Calling Gemini on {n_route} rows (est. cost ~${n_route*EST_COST_PER_CALL:.2f}) ...")
        subset = df[df["routed_to_gemini"]].copy()
        fewshot = build_fewshot_block(DEFAULT_TRAIN, args.shots)
        client = make_client()
        t1 = time.time()
        gem = gemini_run(subset, client, args.model, fewshot, args.workers,
                         text_col=args.text_col,
                         input_desc=args.input_desc or "title + tags")
        print(f"Gemini scored {n_route} rows in {time.time()-t1:.0f}s")
        df.loc[df["routed_to_gemini"], "gemini_category"] = gem["gemini_category"].values

    # --- Combine ---------------------------------------------------------
    use_gem_label = df["routed_to_gemini"] & df["gemini_category"].notna()
    df["final_category"] = df["predicted_category"].where(~use_gem_label, df["gemini_category"])
    df["final_category_display"] = df["final_category"].map(to_display_label)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.out or OUT_DIR / f"{args.input.stem}_cascade.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")  # BOM so Excel (zh-TW) reads UTF-8
    print(f"\nSaved: {out_path}")

    # --- Summary ---------------------------------------------------------
    print(f"\nFinal category distribution (display labels):")
    print(df["final_category_display"].value_counts().to_string())
    actually_routed = int(use_gem_label.sum()) if use_gemini else 0
    print(f"\nRouted to Gemini: {actually_routed}/{len(df)} ({actually_routed/len(df):.1%})  "
          f"| DistilBERT-only: {len(df)-actually_routed}")

    if "target_category" in df.columns:
        from sklearn.metrics import accuracy_score
        valid = df[df["target_category"].notna() & df["final_category"].notna()]
        print(f"\nAccuracy vs target_category: "
              f"{accuracy_score(valid['target_category'], valid['final_category']):.4f}  (n={len(valid)})")


if __name__ == "__main__":
    main()
