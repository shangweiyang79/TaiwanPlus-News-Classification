"""
Fetch YouTube transcripts (captions) for Shorts, cached to disk.

Why
---
BITE REEL is a production-format fact: is the piece carried by an interviewee's
soundbites, or narrated by a reporter? The workbook does not record it —
`Reporter` is empty for every joinable Shorts row, and title/description only
hint at it (rule+Gemini detection on text tops out at F1 0.49).

The transcript *does* contain it. A bite reel reads as first-person speech with
no narration; a reported package opens with a reporter setting up the story.

Cached one JSON per video under data/shorts/transcripts/ so re-runs are free and
a partial fetch can be resumed.

Usage:
    python scripts/fetch_shorts_transcripts.py                # gold window only (99)
    python scripts/fetch_shorts_transcripts.py --scope all    # all 450 Shorts
    python scripts/fetch_shorts_transcripts.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHORTS_CSV = PROJECT_ROOT / "data" / "shorts" / "shorts_all.csv"
GOLD_CSV = PROJECT_ROOT / "data" / "shorts" / "bite_reels_gold.csv"
CACHE_DIR = PROJECT_ROOT / "data" / "shorts" / "transcripts"
OUT_CSV = PROJECT_ROOT / "data" / "shorts" / "shorts_transcripts.csv"


def fetch_one(video_id: str, languages: list[str]) -> dict:
    """Returns {video_id, transcript, status}. Never raises — a missing caption
    track is normal and must not abort the batch."""
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        snippets = YouTubeTranscriptApi().fetch(video_id, languages=languages)
        text = " ".join(s.text for s in snippets).strip()
        return {"video_id": video_id, "transcript": text,
                "status": "ok" if text else "empty"}
    except Exception as e:  # noqa: BLE001 — disabled/absent captions, region blocks, etc.
        return {"video_id": video_id, "transcript": "",
                "status": f"{type(e).__name__}"}


# Definitive outcomes worth caching. Everything else (IpBlocked from rate limiting,
# timeouts, transport errors) is transient — caching those would silently turn a
# throttled run into a permanent "no transcript" and make resuming impossible.
TERMINAL_STATUSES = {"ok", "empty", "TranscriptsDisabled",
                     "NoTranscriptFound", "VideoUnplayable", "VideoUnavailable"}


def cached(video_id: str) -> dict | None:
    f = CACHE_DIR / f"{video_id}.json"
    if not f.exists():
        return None
    try:
        rec = json.loads(f.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — a truncated cache file just means refetch
        return None
    return rec if rec.get("status") in TERMINAL_STATUSES else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--shorts", type=Path, default=SHORTS_CSV)
    p.add_argument("--scope", choices=["gold", "all"], default="gold",
                   help="gold = the BITE REEL evaluation window (default)")
    p.add_argument("--since", default=None,
                   help="only Shorts published on/after this date (e.g. 2026-01-01)")
    p.add_argument("--until", default=None, help="only Shorts published before this date")
    p.add_argument("--languages", default="en,zh-Hant,zh-TW,zh")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--refresh", action="store_true", help="ignore the cache")
    p.add_argument("--out", type=Path, default=OUT_CSV)
    args = p.parse_args()

    if not args.shorts.exists():
        sys.exit(f"ERROR: {args.shorts} not found — run build_shorts_dataset.py first")

    shorts = pd.read_csv(args.shorts)
    if args.scope == "gold":
        if not GOLD_CSV.exists():
            sys.exit(f"ERROR: {GOLD_CSV} not found — "
                     "run detect_bite_reel.py --build-gold first")
        ids = pd.read_csv(GOLD_CSV)["video_id"].tolist()
        shorts = shorts[shorts["video_id"].isin(ids)]
    if args.since or args.until:
        ts = pd.to_datetime(shorts["time_published"], errors="coerce")
        if args.since:
            shorts = shorts[ts >= pd.Timestamp(args.since)]
        if args.until:
            shorts = shorts[pd.to_datetime(shorts["time_published"], errors="coerce")
                            < pd.Timestamp(args.until)]
    ids = shorts["video_id"].dropna().astype(str).tolist()
    languages = [s.strip() for s in args.languages.split(",") if s.strip()]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    todo: list[str] = []
    for vid in ids:
        hit = None if args.refresh else cached(vid)
        (results if hit else todo).append(hit or vid)  # type: ignore[arg-type]
    print(f"{len(ids)} Shorts in scope: {len(results)} cached, {len(todo)} to fetch")

    if todo:
        try:
            from tqdm import tqdm
            bar = tqdm(total=len(todo), desc="transcripts", unit="video")
        except ImportError:
            bar = None
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(fetch_one, v, languages): v for v in todo}
            for fut in as_completed(futures):
                rec = fut.result()
                if rec["status"] in TERMINAL_STATUSES:
                    (CACHE_DIR / f"{rec['video_id']}.json").write_text(
                        json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                results.append(rec)
                if bar:
                    bar.update(1)
        if bar:
            bar.close()

    transient = [r for r in results if r["status"] not in TERMINAL_STATUSES]
    if transient:
        print(f"\nWARNING: {len(transient)} row(s) failed transiently "
              f"(e.g. {transient[0]['status']}) — NOT cached, so a re-run retries them.")
        print("  YouTube rate-limits bursts. Re-run later with --workers 1 to resume.")

    df = pd.DataFrame(results)
    df["n_chars"] = df["transcript"].str.len()
    ok = df["status"] == "ok"
    print(f"\nRetrieved: {int(ok.sum())} / {len(df)} ({ok.mean():.0%})")
    print("\nstatus breakdown:")
    print("  " + df["status"].value_counts().to_string().replace("\n", "\n  "))
    if ok.any():
        print(f"\ntranscript length (chars): median {df.loc[ok, 'n_chars'].median():.0f}, "
              f"min {df.loc[ok, 'n_chars'].min():.0f}, max {df.loc[ok, 'n_chars'].max():.0f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("video_id").to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {args.out}   (cache: {CACHE_DIR})")


if __name__ == "__main__":
    main()
