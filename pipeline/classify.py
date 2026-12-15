"""
Stage 3 — Classify: two paths, kept separate because they were measured
separately.

Horizontal video -> confidence-gated cascade. DistilBERT scores every row; only
rows below `CASCADE_THRESHOLD` reach Gemini. Cascade and pure Gemini tie at
~0.81 on the human-verified test set, so DistilBERT is here to keep ~60% of
traffic off the paid API, not to win accuracy.

Shorts -> pure Gemini, plus a `bite_reel` production-format flag. DistilBERT is
not used at all: on the Shorts gold set it scores 0.76 against Gemini's 0.97,
and giving it real tags does not close the gap (0.763 -> 0.763; 0.816 with the
description on top). The gap is an order of magnitude above the ~3.3% run-to-run
nondeterminism, so it is not a measurement artifact.
"""

from __future__ import annotations

import os
import warnings

import pandas as pd

from . import config as C
from distilbert_infer import predict as distilbert_predict  # noqa: E402
from gemini_classify import (  # noqa: E402
    build_fewshot_block, make_client, run as gemini_run,
)

EST_COST_PER_CALL = 0.001  # USD, rough, at ~2.5k in / 80 out tokens


def _blank_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Unlabelled result columns with real dtypes.

    A bare `pd.NA` produces an all-NA object column, and concatenating that with
    a labelled frame lets pandas re-infer the other side's dtype — which turned
    the boolean bite_reel column into floats.
    """
    return df.assign(
        new_category=pd.Series(pd.NA, index=df.index, dtype="object"),
        confidence=pd.Series(pd.NA, index=df.index, dtype="Float64"),
        source=pd.Series(pd.NA, index=df.index, dtype="object"),
    )


def _gemini_available() -> bool:
    if os.environ.get("GEMINI_API_KEY"):
        return True
    print("  WARNING: GEMINI_API_KEY not set — skipping every Gemini call")
    return False


def classify_video(df: pd.DataFrame, *, threshold: float = C.CASCADE_THRESHOLD,
                   model: str = C.GEMINI_MODEL, shots: int = C.GEMINI_SHOTS,
                   workers: int = C.GEMINI_WORKERS,
                   no_gemini: bool = False) -> pd.DataFrame:
    """Cascade. Returns the frame with new_category / confidence / source."""
    if df.empty:
        return _blank_labels(df)

    out = distilbert_predict(df, text_col="text_video")
    out["new_category"] = out["predicted_category"]
    out["confidence"] = out["confidence_score"]
    out["source"] = C.SOURCE_DISTILBERT

    routed = out["confidence_score"] < threshold
    n = int(routed.sum())
    print(f"  DistilBERT: {len(out)} rows, mean conf {out['confidence_score'].mean():.3f}; "
          f"{n} below {threshold} ({n / len(out):.0%})")

    if n and not no_gemini and _gemini_available():
        print(f"  escalating {n} row(s) to Gemini (~${n * EST_COST_PER_CALL:.2f})")
        gem = gemini_run(out[routed].copy(), make_client(), model,
                         build_fewshot_block(C.TRAIN_CSV, shots), workers,
                         text_col="text_video", input_desc="title + tags")
        # Only take rows Gemini actually decided; an ERROR row keeps DistilBERT's
        # answer rather than becoming a null in the output table.
        ok = gem["gemini_category"].notna() & ~gem["gemini_category"].astype(str).str.contains("ERROR")
        idx = gem.index[ok]
        out.loc[idx, "new_category"] = gem.loc[idx, "gemini_category"]
        out.loc[idx, "source"] = C.SOURCE_CASCADE_GEMINI
        # `confidence` deliberately keeps DistilBERT's ORIGINAL top-1 softmax even
        # though Gemini supplied the label. Overwriting it with Gemini's
        # self-reported number destroys the only usable triage signal: Gemini
        # never reports below ~0.85, so the column loses its low tail entirely
        # and nothing can be filtered on it. DistilBERT's score still says "this
        # row was hard", which is what a reviewer wants to sort by. `source`
        # already records who actually decided.
        #
        # This also matches social_hub.vod_category, the 2026-01..06 backfill —
        # one column, one meaning, across the whole table.
        if (~ok).any():
            print(f"  {int((~ok).sum())} Gemini call(s) failed — kept DistilBERT's label")
    elif n and no_gemini:
        print("  --no-gemini: low-confidence rows keep DistilBERT's label")

    return out


def classify_shorts(df: pd.DataFrame, *, model: str = C.GEMINI_MODEL,
                    shots: int = C.GEMINI_SHOTS, workers: int = C.GEMINI_WORKERS,
                    no_gemini: bool = False) -> pd.DataFrame:
    """Pure Gemini. No DistilBERT fallback — it would be worse than leaving it blank."""
    if df.empty:
        return _blank_labels(df)

    out = df.copy()
    if no_gemini or not _gemini_available():
        print(f"  Shorts: {len(out)} row(s) left unlabelled (Gemini unavailable)")
        return _blank_labels(out)

    print(f"  Shorts: {len(out)} row(s) -> Gemini (~${len(out) * EST_COST_PER_CALL:.2f})")
    gem = gemini_run(out, make_client(), model,
                     build_fewshot_block(C.TRAIN_CSV, shots), workers,
                     text_col="text_shorts",
                     input_desc="Shorts title + tags + description")
    bad = gem["gemini_category"].isna() | gem["gemini_category"].astype(str).str.contains("ERROR")
    gem["new_category"] = gem["gemini_category"].where(~bad)
    gem["confidence"] = gem["gemini_confidence"].where(~bad)
    gem["source"] = pd.Series(C.SOURCE_SHORTS_GEMINI, index=gem.index).where(~bad)
    if bad.any():
        print(f"  {int(bad.sum())} Gemini call(s) failed — left blank for review")
    return gem


def detect_bite_reels(df: pd.DataFrame, *, model: str = C.GEMINI_MODEL,
                      workers: int = 6, enabled: bool = True) -> pd.Series:
    """
    `bite_reel` for the Shorts rows: interviewee soundbites carrying the piece
    with no reporter voiceover. A production-format attribute, orthogonal to the
    9 content classes, so it never enters the label encoder.

    Uses the video layer (Gemini watches the short): P/R/F1 0.941 on the 81-row
    gold set, against 0.588 for the text layers. Captions are disabled on ~54%
    of Shorts — June 2026 had 0 of 27 — so a transcript-based layer decides
    nothing at all on new months. Costs ~11.7k input tokens and ~14s per video.
    """
    if df.empty or not enabled or not _gemini_available():
        return pd.Series(pd.NA, index=df.index, dtype="boolean")

    from detect_bite_reel import _run_pool, judge_video  # noqa: E402

    print(f"  bite_reel: watching {len(df)} short(s) "
          f"(~{len(df) * 11.7:.0f}k input tokens, ~{len(df) * 14 / workers:.0f}s)")
    client = make_client()
    titles = df["title_clean"] if "title_clean" in df else df["video_title"]

    def judge(i):
        return i, judge_video(client, model, str(titles.loc[i]), str(df.loc[i, "video_url"]))

    results = _run_pool(judge, list(df.index), workers, "BITE REEL (video)")
    # An API error comes back as (False, 0.0, "ERROR: ..."). Writing that False
    # into the table would read downstream as a confirmed negative, so failures
    # stay NULL — undetermined is not the same as "not a bite reel".
    return pd.Series(
        {i: (flag if not why.startswith("ERROR:") else pd.NA)
         for i, (flag, _conf, why) in results.items()},
        dtype="boolean").reindex(df.index)


def run(df: pd.DataFrame, *, threshold: float = C.CASCADE_THRESHOLD,
        no_gemini: bool = False, bite_reel: bool = True,
        model: str = C.GEMINI_MODEL, workers: int = C.GEMINI_WORKERS) -> pd.DataFrame:
    print("[3/4] CLASSIFY")
    if df.empty:
        return df

    is_short = df["type"] == "Shorts"
    video = classify_video(df[~is_short].copy(), threshold=threshold,
                           model=model, workers=workers, no_gemini=no_gemini)
    shorts = classify_shorts(df[is_short].copy(), model=model,
                             workers=workers, no_gemini=no_gemini)

    shorts["bite_reel"] = detect_bite_reels(
        shorts, model=model, enabled=bite_reel and not no_gemini)
    # Not a horizontal-video attribute. Typed nullable-boolean rather than a bare
    # pd.NA so concat keeps it boolean instead of widening the Shorts half to float.
    video["bite_reel"] = pd.Series(pd.NA, index=video.index, dtype="boolean")

    # Concat only the columns the loader needs. Carrying the full working frames
    # through means an all-NA column in one half silently changes the other
    # half's dtype (pandas FutureWarning), which turned bite_reel into floats.
    keep = ["video_id", "video_title", "time_published", "type", "tag_list", "program",
            "new_category", "confidence", "source", "bite_reel"]
    parts = [p[[c for c in keep if c in p.columns]] for p in (video, shorts) if not p.empty]
    if not parts:
        return video
    # pandas warns that it may stop inferring dtypes from all-NA columns here (a
    # half with no labels at all is normal: --no-gemini leaves every Short blank).
    # The inference is irrelevant because the dtypes are pinned immediately after,
    # which is also what stops bite_reel widening from boolean to float.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = pd.concat(parts, ignore_index=True)
    out = out.astype({"new_category": "object", "source": "object",
                      "confidence": "Float64", "bite_reel": "boolean"})
    labelled = out["new_category"].notna().sum()
    print(f"  labelled {labelled}/{len(out)} rows")
    if labelled:
        print("  " + out["new_category"].value_counts().to_string().replace("\n", "\n  "))
    return out
