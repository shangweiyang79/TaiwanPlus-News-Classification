"""
Gemini few-shot news classifier — benchmark alternative to the fine-tuned DistilBERT.

Why this exists
---------------
DistilBERT (66M params) must learn the 9-class boundaries purely from ~3,300
training samples; it has no idea what "US Relations vs International Relations"
means beyond what the data shows. Gemini, pre-trained on trillions of tokens,
already "understands" the task — so the precise schema definitions in CLAUDE.md
can be handed to it directly as instructions, plus a handful of few-shot
examples. No fine-tuning, no GPU, no retraining on schema drift.

This script classifies the SAME held-out test split the DistilBERT model was
evaluated on (data/splits/test.csv, 1,179 rows, 9 classes, Others excluded), so
the accuracy / per-class F1 numbers are directly comparable to the ~76.8%
DistilBERT baseline.

Pipeline
--------
  test.csv  ──►  build prompt (schema defs + K few-shot per class)
            ──►  Gemini structured output {category, confidence, reasoning}
            ──►  predictions CSV + classification report

Setup
-----
    pip install google-genai python-dotenv scikit-learn pandas tqdm
    # GEMINI_API_KEY must be in .env (already present)

Usage
-----
    # cheap smoke test on 30 rows first (recommended before full run)
    python scripts/gemini_classify.py --limit 30

    # full test-set benchmark
    python scripts/gemini_classify.py

    # classify an arbitrary inference CSV (no ground truth → skips metrics)
    python scripts/gemini_classify.py --input data/news_2603.csv

    # knobs
    python scripts/gemini_classify.py --model gemini-2.5-flash-lite --shots 2 --workers 12
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Model and thinking level for every Gemini call in this repo (classification,
# cascade, Shorts, BITE REEL all go through generate_json below).
# 2026-12-15: gemini-4-hydrogen at thinking "low". On the human-verified sets it
# ties gemini-3.6-flash (horizontal 0.8075 vs 0.8075, Shorts 0.931 vs 0.937, within
# the ~3% nondeterminism floor); its default thinking ("high") scored lower
# (0.7956) and ran ~50% slower, so the level is pinned rather than left to default.
# GEMINI_THINKING_LEVEL="" sends no thinking config (needed for older models
# that reject thinking_level).
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
THINKING_LEVEL = os.environ.get("GEMINI_THINKING_LEVEL", "low").strip() or None

DEFAULT_TEST = PROJECT_ROOT / "data" / "splits" / "test.csv"
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "splits" / "train.csv"
OUT_DIR = PROJECT_ROOT / "results" / "gemini"

# The 9 semantic classes the test set uses (Others is excluded from test —
# it's a catch-all, not a semantic class). Order matches DistilBERT's labels.
CLASSES = [
    "International Relations",
    "Tech and Business",
    "Culture and Lifestyle",
    "China Relations",
    "Military",
    "Social and Rights",
    "Politics",
    "Environment and Climate",
    "US Relations",
]


# --- Structured-output schema -------------------------------------------
# A str-Enum forces Gemini's `category` into exactly one valid label.
Category = Enum("Category", {c.replace(" ", "_"): c for c in CLASSES}, type=str)


class Classification:
    """Lightweight container (pydantic-free to keep deps minimal)."""

    def __init__(self, category: str, confidence: float, reasoning: str):
        self.category = category
        self.confidence = confidence
        self.reasoning = reasoning


# --- System instruction: the CLAUDE.md target schema, condensed ---------
SYSTEM_INSTRUCTION = """\
You are a precise news-classification engine for TaiwanPlus, an English-language
Taiwanese news outlet. Classify each news item into EXACTLY ONE of 9 categories.
Base your decision on WHO the story is primarily about (the primary actor), not
merely who is mentioned.

CATEGORIES (scope + boundaries):

1. International Relations
   International and diplomatic news whose primary axis is NOT specifically a
   Taiwan-US or Taiwan-China bilateral relationship. Includes: third-country
   events (wars, regional/global politics, international organizations) AND
   Taiwan's own diplomacy / participation with the rest of the world — allies,
   Europe, Japan, the UN and international forums, representative offices,
   passport/visa matters, a Taiwanese leader's OVERSEAS engagement.
   (Europe, Middle East, Ukraine, Africa, Asia-Pacific events, Taiwan-Japan /
   Taiwan-Europe / Taiwan-ally diplomacy.)
   Boundary: counterpart is specifically the US -> US Relations; specifically
   China/PRC or cross-strait -> China Relations; purely DOMESTIC Taiwan
   politics (elections, legislature, parties) -> Politics. Taiwan being the
   actor does NOT exclude this class — only a US- or China-specific counterpart
   moves it out.

2. Tech and Business
   ALL economic content: corporate news (earnings, M&A, IPO), tech industry
   (Nvidia, TSMC, AI), markets (stocks, oil, FX), AND macroeconomy / monetary
   policy (Fed, interest rates, inflation, GDP), commercial-side trade.
   NOTE: a Fed rate decision belongs HERE, not US Relations. Only route Fed
   news to US Relations if a US political actor (Trump appointing the chair) is
   the primary subject.

3. Culture and Lifestyle
   Arts, entertainment, travel, food, sports, indigenous & Taiwan-specific
   culture. (A cultural LGBTQ pride event is here; LGBTQ legislation is Social.)

4. China Relations
   Stories where China (PRC), Hong Kong, or cross-strait relations is the
   PRIMARY subject. PLA actions in the Taiwan Strait are here; PLA weapons
   systems alone are Military.

5. Military
   Defense procurement, weapons systems, military doctrine, exercises, defense
   strategy. Hot wars in progress (Ukraine, Gaza) are International Relations
   unless the story is purely about hardware/procurement/doctrine.

6. Social and Rights
   Domestic social issues: labor, human rights, non-economic public policy,
   education, crime, public health, LGBTQ rights, indigenous issues.

7. Politics
   DOMESTIC Taiwan politics: elections, legislative process, parties,
   government structure. A Taiwanese leader's OVERSEAS trip / foreign
   engagement is International Relations, not here.

8. Environment and Climate
   Climate change, natural disasters, environmental policy, wildlife, energy
   (especially renewables / Taiwan's energy transition). Energy company
   earnings are Tech and Business; energy policy/emissions are here.

9. US Relations
   US as PRIMARY actor: US domestic politics, US foreign-policy actions
   (especially toward Taiwan), Taiwan-US bilateral, US-China when US-framed.

TIE-BREAKING (apply in order):
1. Primary actor wins: who the news is ABOUT, not who is mentioned.
   "Trump warns Iran" → US Relations (not International Relations).
2. Action vs commentary: a political ACTION by the US → US Relations;
   analysis/commentary on a foreign event → International Relations.
3. When a story is framed as US action toward China → US Relations;
   when it's China's response/posture → China Relations. If still ambiguous,
   default to US Relations.
4. Taiwan diplomacy: Taiwan-US counterpart → US Relations; Taiwan-China /
   cross-strait → China Relations; Taiwan with any OTHER country, ally, or
   international body → International Relations (NOT Politics).

Return your answer via the structured schema: the single best category, a
confidence in [0,1], and a one-sentence reasoning citing the primary actor.\
"""


def build_fewshot_block(train_path: Path, shots: int, seed: int = 42) -> str:
    """Sample `shots` examples per class from the training split (deterministic)."""
    if shots <= 0 or not train_path.exists():
        return ""
    df = pd.read_csv(train_path)
    df = df[df["target_category"].isin(CLASSES)]
    lines = ["Here are labeled examples illustrating the boundaries:\n"]
    for cls in CLASSES:
        sub = df[df["target_category"] == cls]
        if sub.empty:
            continue
        sample = sub.sample(n=min(shots, len(sub)), random_state=seed)
        for _, r in sample.iterrows():
            text = combined_text(r.get("video_title"), r.get("Tag"))
            lines.append(f'- "{text[:200]}"  →  {cls}')
    lines.append("")  # trailing newline
    return "\n".join(lines)


def combined_text(title, tag) -> str:
    """Match DistilBERT's input: video_title + ' ' + Tag."""
    title = "" if title is None or (isinstance(title, float) and pd.isna(title)) else str(title)
    tag = "" if tag is None or (isinstance(tag, float) and pd.isna(tag)) else str(tag)
    return f"{title} {tag}".strip()


def make_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("ERROR: GEMINI_API_KEY not found in environment or .env")
    from google import genai
    from google.genai import types
    # Per-request timeout (ms): without it a single hung socket blocks the whole
    # ThreadPoolExecutor run forever (the retry ladder only fires on *caught*
    # exceptions, never on a silent socket stall). 60s fails fast → retry path.
    return genai.Client(api_key=api_key,
                        http_options=types.HttpOptions(timeout=60_000))


def with_thinking(config):
    """`config` with THINKING_LEVEL applied, unless the caller already set one."""
    if not THINKING_LEVEL or getattr(config, "thinking_config", None) is not None:
        return config
    from google.genai import types
    return config.model_copy(update={
        "thinking_config": types.ThinkingConfig(thinking_level=THINKING_LEVEL)})


def generate_json(client, model: str, prompt: str, config,
                  max_retries: int = 5) -> dict:
    """
    One structured-JSON call with exponential-backoff retry on transient errors.

    Task-agnostic so other Gemini callers (e.g. detect_bite_reel.py) reuse this
    retry ladder instead of re-deriving it. Raises the last exception if every
    attempt fails — callers decide what an unrecoverable row looks like.
    """
    import json

    config = with_thinking(config)
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model, contents=prompt, config=config,
            )
            return json.loads(resp.text)
        except Exception as e:  # noqa: BLE001 — retry any transient API/parse error
            last_err = e
            msg = (str(e) + " " + type(e).__name__).lower()
            transient = any(k in msg for k in ("429", "resource", "exhaust",
                                               "unavailable", "503", "500",
                                               "deadline", "timeout", "timed out"))
            if attempt < max_retries - 1 and transient:
                time.sleep(min(2 ** attempt, 30))  # 1,2,4,8,16,30s cap
                continue
            break
    raise last_err  # type: ignore[misc]


def classify_one(client, model: str, fewshot: str, text: str,
                 max_retries: int = 5,
                 input_desc: str = "title + tags") -> Classification:
    """Single classification with exponential-backoff retry on transient errors."""
    from google.genai import types

    prompt = (
        f"{fewshot}\nClassify this news item ({input_desc}):\n\n\"{text}\"\n\n"
        "Which single category best fits, per the rules?"
    )
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema={
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": CLASSES},
                "confidence": {"type": "number"},
                "reasoning": {"type": "string"},
            },
            "required": ["category"],
        },
    )

    try:
        data = generate_json(client, model, prompt, config, max_retries)
    except Exception as e:  # noqa: BLE001
        return Classification(category="ERROR", confidence=0.0,
                              reasoning=f"{type(e).__name__}: {e}")

    cat = data.get("category", "")
    if cat not in CLASSES:
        # Defensive: snap to closest valid label by substring, else flag
        cat = next((c for c in CLASSES if c.lower() in str(cat).lower()), "UNKNOWN")
    return Classification(
        category=cat,
        confidence=float(data.get("confidence", 0.0) or 0.0),
        reasoning=str(data.get("reasoning", "")),
    )


def resolve_texts(df: pd.DataFrame, text_col: str | None = None) -> list[str]:
    """Prompt text per row: `video_title + Tag` by default, or a pre-assembled
    column (see distilbert_infer.resolve_texts for the rationale)."""
    if text_col:
        if text_col not in df.columns:
            raise KeyError(f"--text-col {text_col!r} not in input "
                           f"(columns: {', '.join(df.columns)})")
        return df[text_col].fillna("").astype(str).tolist()
    return [combined_text(r.video_title, getattr(r, "Tag", None))
            for r in df.itertuples(index=False)]


def run(df: pd.DataFrame, client, model: str, fewshot: str,
        workers: int, text_col: str | None = None,
        input_desc: str = "title + tags") -> pd.DataFrame:
    texts = resolve_texts(df, text_col)
    n = len(texts)
    results: list[Classification | None] = [None] * n

    try:
        from tqdm import tqdm
        bar = tqdm(total=n, desc=f"Gemini ({model})", unit="row")
    except ImportError:
        bar = None

    def work(i: int):
        return i, classify_one(client, model, fewshot, texts[i],
                               input_desc=input_desc)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, i) for i in range(n)]
        for fut in as_completed(futures):
            i, res = fut.result()
            results[i] = res
            if bar:
                bar.update(1)
    if bar:
        bar.close()

    out = df.copy()
    out["gemini_category"] = [r.category for r in results]
    out["gemini_confidence"] = [round(r.confidence, 3) for r in results]
    out["gemini_reasoning"] = [r.reasoning for r in results]
    return out


def evaluate(out: pd.DataFrame) -> None:
    if "target_category" not in out.columns:
        print("\n(no `target_category` column — skipping metrics)")
        return
    from sklearn.metrics import accuracy_score, classification_report

    valid = out[out["gemini_category"].isin(CLASSES)
                & out["target_category"].isin(CLASSES)]
    n_err = (out["gemini_category"] == "ERROR").sum()
    if n_err:
        print(f"\nWARNING: {n_err} rows returned ERROR (API/parse failures) "
              "— excluded from metrics.")

    y_true = valid["target_category"]
    y_pred = valid["gemini_category"]

    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'=' * 60}")
    print(f"GEMINI FEW-SHOT — accuracy on test set: {acc:.4f}  (n={len(valid)})")
    print(f"DistilBERT baseline (same test set):     0.7680")
    print(f"{'=' * 60}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, labels=CLASSES, zero_division=0))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=DEFAULT_TEST,
                   help=f"input CSV (default: {DEFAULT_TEST})")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Gemini model id (default: {DEFAULT_MODEL}, thinking "
                        f"{THINKING_LEVEL or 'off'} via GEMINI_THINKING_LEVEL; "
                        "gemini-2.5-flash is retired for new API keys)")
    p.add_argument("--shots", type=int, default=3,
                   help="few-shot examples per class from train.csv (default: 3, 0=zero-shot)")
    p.add_argument("--workers", type=int, default=8,
                   help="concurrent API calls (default: 8; lower if rate-limited)")
    p.add_argument("--limit", type=int, default=None,
                   help="only classify first N rows (cheap smoke test)")
    p.add_argument("--out", type=Path, default=None,
                   help="output predictions CSV (default: results/gemini/<name>_gemini.csv)")
    p.add_argument("--text-col", default=None,
                   help="use this pre-assembled column as prompt text instead of "
                        "video_title + Tag (e.g. text_desc for Shorts)")
    p.add_argument("--input-desc", default=None,
                   help="how to describe the input in the prompt "
                        "(default: 'title + tags')")
    args = p.parse_args()

    if not args.input.exists():
        sys.exit(f"ERROR: input not found: {args.input}")

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit).copy()
    print(f"Loaded {len(df)} rows from {args.input.name}")

    fewshot = build_fewshot_block(DEFAULT_TRAIN, args.shots)
    if fewshot:
        print(f"Few-shot: {args.shots} examples/class "
              f"({fewshot.count('→')} total) from train.csv")
    else:
        print("Few-shot: disabled (zero-shot)")

    client = make_client()
    t0 = time.time()
    out = run(df, client, args.model, fewshot, args.workers,
              text_col=args.text_col,
              input_desc=args.input_desc or "title + tags")
    dt = time.time() - t0
    print(f"\nClassified {len(out)} rows in {dt:.0f}s "
          f"({len(out) / dt:.1f} rows/s, {args.workers} workers)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.out or OUT_DIR / f"{args.input.stem}_gemini.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: without the BOM Excel on a zh-TW system reads these as cp950 and
    # every non-ASCII title comes out as mojibake.
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved predictions: {out_path}")

    evaluate(out)


if __name__ == "__main__":
    main()
