"""
Local (CPU) DistilBERT inference — recreates the notebook's prediction step
outside Colab, and crucially emits a per-row confidence score (top-1 softmax)
plus the top-3 distribution.

Why this exists
---------------
The training notebook saves test predictions WITHOUT confidence, so a
confidence-gated hybrid cascade (DistilBERT → Gemini for low-confidence rows)
isn't possible from the saved files. This script reloads the saved model
artifacts in `models/improved_model_distilbert/` and re-scores any CSV,
matching the notebook's input format (video_title + ' ' + Tag).

Usage
-----
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers

    python scripts/distilbert_infer.py                       # scores data/splits/test.csv
    python scripts/distilbert_infer.py --input data/news.csv
    python scripts/distilbert_infer.py --out results/foo.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "improved_model_distilbert"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "splits" / "test.csv"
OUT_DIR = PROJECT_ROOT / "results" / "distilbert"

MAX_LEN = 256
BATCH = 32

# --- Text preprocessing — MUST stay identical to preprocess_data() in
# --- news_classification_model.ipynb cell 5, or the model sees text it was
# --- never trained on (suffixes / JSON brackets) and accuracy drops ~3-4%.
_SUFFIXES = [r"｜TaiwanPlus News", r"\|TaiwanPlus News",
             r"- TaiwanPlus News", r"TaiwanPlus News"]


def clean_title(title) -> str:
    if pd.isna(title):
        return ""
    title = str(title)
    for suffix in _SUFFIXES:
        title = re.sub(suffix, "", title, flags=re.IGNORECASE)
    return title.strip(" ｜|-")


def clean_tag(tag) -> str:
    if pd.isna(tag) or tag == "":
        return ""
    tag = str(tag)
    tag = tag.strip("[]")
    tag = tag.replace('"', "").replace("'", "")
    tag = tag.replace(",", " ")
    tag = re.sub(r"\s+", " ", tag)
    return tag.strip()


def combined_text(title, tag) -> str:
    text = f"{clean_title(title)} {clean_tag(tag)}".strip()
    return re.sub(r"\s+", " ", text)


def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()
    import joblib  # label_encoder.pkl loads cleanly via joblib across sklearn versions
    le = joblib.load(MODEL_DIR / "label_encoder.pkl")
    return tok, model, le, torch


def resolve_texts(df: pd.DataFrame, text_col: str | None = None) -> list[str]:
    """
    Model input for each row.

    Default: `combined_text(video_title, Tag)` — the training-time recipe.
    `text_col`: use that column verbatim, for inputs whose text was assembled
    upstream (e.g. Shorts, where Tag is empty and the signal has to be rebuilt
    from title hashtags + description — see build_shorts_dataset.py). Such a
    column is already cleaned, so re-running clean_title/clean_tag would be wrong.
    """
    if text_col:
        if text_col not in df.columns:
            raise KeyError(f"--text-col {text_col!r} not in input "
                           f"(columns: {', '.join(df.columns)})")
        return df[text_col].fillna("").astype(str).tolist()
    return [combined_text(getattr(r, "video_title", None), getattr(r, "Tag", None))
            for r in df.itertuples(index=False)]


def predict(df: pd.DataFrame, text_col: str | None = None) -> pd.DataFrame:
    tok, model, le, torch = load_model()
    texts = resolve_texts(df, text_col)

    preds, confs, top3 = [], [], []
    try:
        from tqdm import tqdm
        rng = tqdm(range(0, len(texts), BATCH), desc="DistilBERT (CPU)", unit="batch")
    except ImportError:
        rng = range(0, len(texts), BATCH)

    with torch.no_grad():
        for i in rng:
            batch = texts[i:i + BATCH]
            enc = tok(batch, truncation=True, padding=True,
                      max_length=MAX_LEN, return_tensors="pt")
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            conf, idx = probs.max(dim=-1)
            preds.extend(le.inverse_transform(idx.numpy()))
            confs.extend(conf.numpy().tolist())
            # top-3
            tk = torch.topk(probs, k=min(3, probs.shape[-1]), dim=-1)
            for row_idx, row_val in zip(tk.indices.numpy(), tk.values.numpy()):
                labels = le.inverse_transform(row_idx)
                top3.append("; ".join(f"{l}:{v:.3f}" for l, v in zip(labels, row_val)))

    out = df.copy()
    out["predicted_category"] = preds
    out["confidence_score"] = [round(c, 4) for c in confs]
    out["top_3_predictions"] = top3
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--text-col", default=None,
                   help="use this pre-assembled column as model input instead of "
                        "video_title + Tag (e.g. text_desc for Shorts)")
    args = p.parse_args()

    if not MODEL_DIR.exists():
        sys.exit(f"ERROR: model dir not found: {MODEL_DIR}")
    if not args.input.exists():
        sys.exit(f"ERROR: input not found: {args.input}")

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows from {args.input.name}")
    out = predict(df, text_col=args.text_col)
    if args.text_col:
        print(f"Input text column: {args.text_col}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.out or OUT_DIR / f"{args.input.stem}_distilbert.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")  # BOM so Excel (zh-TW) reads UTF-8
    print(f"Saved: {out_path}")

    if "target_category" in out.columns:
        from sklearn.metrics import accuracy_score
        valid = out[out["target_category"].notna()]
        acc = accuracy_score(valid["target_category"], valid["predicted_category"])
        print(f"Accuracy: {acc:.4f}  (n={len(valid)})")
        print(f"Mean confidence: {out['confidence_score'].mean():.3f}")
        print(f"Low-confidence (<0.50) rows: {(out['confidence_score'] < 0.50).sum()}")


if __name__ == "__main__":
    main()
