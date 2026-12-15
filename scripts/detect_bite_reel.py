"""
Flag Shorts that are BITE REELS — cut entirely from interviewee soundbites,
with no reporter voiceover.

This is a PRODUCTION-FORMAT attribute, orthogonal to the 9 content categories:
a bite reel still has a topic. So it lands in its own `bite_reel` boolean column
and never touches label_encoder.pkl.

Ground truth: data/BITE Reels (IG, 2026).xlsx
    `YT Shorts` sheet  → video_id parsed out of the shorts/<id> links  (11 rows)
    `IG` sheet         → Topic matched against normalised Shorts titles (+1)
    → 12 confirmed positives, all inside 2026-01..2026-05.

Honest limits, stated up front:
  * The 87 negatives in that window are only "not on the IG/YT list". The `FB`
    sheet's 15 rows are bare links with no title or date, so they cannot be
    joined — a real bite reel may be sitting in the negative set. The gold CSV
    carries a NEGATIVE_ASSUMED column so those can be corrected by hand.
  * Format is weakly observable from a title. Positive and negative titles are
    not visibly different, and duration does not separate them either
    (positives mean 118s vs negatives 111s). Where a Description exists the
    signal is strong ("TaiwanPlus spoke with <expert>", a quote-led lead), but
    Description is missing for ~2/3 of Shorts and for ALL of 2026-03/04.
    Expect recall to be limited by that, and read the --eval numbers rather
    than assuming a rate.

Usage:
    python scripts/detect_bite_reel.py --build-gold      # ground truth only
    python scripts/detect_bite_reel.py                   # detect over all Shorts
    python scripts/detect_bite_reel.py --eval            # detect + score vs gold
    python scripts/detect_bite_reel.py --rules-only      # no API calls
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_shorts_dataset import norm_key  # noqa: E402  — same title-join key
from gemini_classify import DEFAULT_MODEL, generate_json, make_client  # noqa: E402

SHORTS_CSV = PROJECT_ROOT / "data" / "shorts" / "shorts_all.csv"
BITE_XLSX = PROJECT_ROOT / "data" / "BITE Reels (IG, 2026).xlsx"
GOLD_CSV = PROJECT_ROOT / "data" / "shorts" / "bite_reels_gold.csv"
TRANSCRIPTS_CSV = PROJECT_ROOT / "data" / "shorts" / "shorts_transcripts.csv"
CACHE_DIR = PROJECT_ROOT / "data" / "shorts" / "transcripts"  # written by fetch_shorts_transcripts.py
OUT_CSV = PROJECT_ROOT / "results" / "shorts" / "shorts_bite_reel.csv"

# The window the IG/YT reference list actually covers. Outside it, absence from the
# list means nothing, so scoring there would be meaningless.
#
# The end is derived from the LAST DATE IN THE IG SHEET, not the calendar month.
# The editor supplied bite reels only up to 2026-05-13; scoring to 2026-05-31 counted
# 7 later Shorts as "negatives" purely because the list had stopped — and the detector
# was right about them. Deriving the bound means it self-corrects as the list grows.
GOLD_START = pd.Timestamp("2026-01-01")
GOLD_END_FALLBACK = pd.Timestamp("2026-06-01")
AUDIT_CSV = PROJECT_ROOT / "data" / "shorts" / "bite_reels_audit.csv"
# Human-owned and append-only. Kept separate from the audit sheet because that one
# is regenerated every run: once a verdict settles a row it is no longer "disputed",
# so storing verdicts there would delete the very decision that settled them and the
# gold set would silently revert.
VERDICTS_CSV = PROJECT_ROOT / "data" / "shorts" / "bite_reels_verdicts.csv"
VERDICT_COL = "VERDICT_is_bite_reel"

# Description patterns that mark an interview-led piece. Verified against the
# confirmed positives that have a description.
_RULE_PATTERNS = [
    r"TaiwanPlus\s+(?:spoke|sat down|talked|speaks)\s+(?:with|to)",
    r"(?:spoke|speaks|sat down|talked)\s+(?:with|to)\s+TaiwanPlus",
    r"tells?\s+TaiwanPlus",
    r"TaiwanPlus\s+asked",
    r"in an interview with TaiwanPlus",
]
_RULE_RE = re.compile("|".join(_RULE_PATTERNS), re.IGNORECASE)
_QUOTE_LEAD_RE = re.compile(r'^\s*["“”\'‘’]')

SYSTEM_INSTRUCTION = """\
You decide whether a TaiwanPlus vertical short (YouTube Shorts / IG Reel) is a
BITE REEL.

A BITE REEL is built entirely from an interviewee's soundbites — an expert,
analyst, official, athlete or member of the public speaking in their own words.
There is NO reporter voiceover narrating the story; the interviewee carries it.

A NON-bite reel is standard reported news: a reporter or anchor narrates events,
with b-roll and possibly a short quoted clip inside a narrated package.

Signals that point to a BITE REEL:
  - the description says TaiwanPlus spoke with / sat down with / interviewed
    a named expert or analyst
  - the description opens with a direct quotation carrying the whole idea
  - the title is an analytical question inviting an expert to answer
    ("How Will X Affect Taiwan?", "What Can Taiwan Learn From Y?")
  - the title centres one person's account ("X Shares Her Story",
    "X Says ...", "X Seeks To ...")

Signals that point AGAINST:
  - a breaking-news event report (crash, fire, protest, official announcement)
  - a roundup of what happened, statistics, or an institutional action
  - quotes present but clearly embedded in a narrated news package

Be conservative: if there is no positive evidence of an interview-led format,
answer false. Roughly one in eight vertical shorts is a bite reel, so false is
the safer default when the text is uninformative.

Return: is_bite_reel (boolean), confidence in [0,1], and a one-sentence reason.\
"""

TRANSCRIPT_SYSTEM_INSTRUCTION = """\
You read the transcript of a TaiwanPlus vertical short and decide whether it is a
BITE REEL.

Unlike a title, the transcript contains the deciding fact directly: WHO IS
TALKING. Judge that, not the topic.

BITE REEL — interviewee speech is present and NO reporter narrates:
  - first-person opinion or testimony ("I think…", "In my view…",
    "Ever since my father got sick…")
  - a named figure delivering remarks, or several speakers' soundbites cut
    together, with no one framing the story between them
  - no sentence that narrates events to the viewer in third-person news voice

The soundbite does NOT have to fill the runtime — a transcript that is short
because music or on-screen text carries the rest is still a bite reel, provided
what IS spoken is an interviewee rather than a reporter. But a transcript with no
substantive interview speech at all (only a greeting, chant or cheer) is not.

NOT a bite reel — a reporter narrates:
  - it opens by setting up an event ("Taiwan recently experienced a magnitude 7
    earthquake…", "Search and rescue efforts are underway…")
  - third-person reporting of facts, figures, dates, official statements
  - a reporter's own voice appears, including when they cite their sourcing
    ("according to experts I've spoken to", "TaiwanPlus has learned")
  - quotes may be present, but they sit INSIDE narration — that is still not a
    bite reel

Decision rule: if any reporter narration is present, answer false. Only answer
true when the interviewee(s) carry the piece end to end.

Note the transcript may contain artefacts such as [music] or ">>" speaker-change
markers; ">>" indicates a new speaker, not narration.

Return: is_bite_reel (boolean), confidence in [0,1], and a one-sentence reason
citing whose voice you heard.\
"""


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------
def load_verdicts(path: Path) -> dict[str, bool]:
    """Human adjudications — they outrank the IG/YT reference list."""
    if not path.exists():
        return {}
    a = pd.read_csv(path)
    if VERDICT_COL not in a.columns:
        return {}
    a = a[a[VERDICT_COL].notna() & (a[VERDICT_COL].astype(str).str.strip() != "")]
    truthy = {"true", "t", "yes", "y", "1"}
    falsy = {"false", "f", "no", "n", "0"}
    out = {}
    for r in a.itertuples():
        v = str(getattr(r, VERDICT_COL)).strip().lower()
        if v in truthy:
            out[r.video_id] = True
        elif v in falsy:
            out[r.video_id] = False
        else:
            print(f"  WARNING: unreadable verdict {v!r} for {r.video_id} — ignored")
    return out


def build_gold(shorts: pd.DataFrame, xlsx: Path,
               verdicts_path: Path = VERDICTS_CSV) -> pd.DataFrame:
    if not xlsx.exists():
        sys.exit(f"ERROR: reference workbook not found: {xlsx}")

    yt = pd.read_excel(xlsx, sheet_name="YT Shorts")
    ids = set(yt["Link"].dropna().astype(str)
              .str.extract(r"shorts/([A-Za-z0-9_-]{6,})")[0].dropna())
    ig = pd.read_excel(xlsx, sheet_name="IG")
    ig_keys = {k for k in ig["Topic"].dropna().map(norm_key) if k}

    ig_last = pd.to_datetime(ig["Date"], errors="coerce").max()
    gold_end = (ig_last + pd.Timedelta(days=1)) if pd.notna(ig_last) else GOLD_END_FALLBACK

    df = shorts.copy()
    df["time_published"] = pd.to_datetime(df["time_published"], errors="coerce")
    df["_k"] = df["video_title"].map(norm_key)

    by_id = df["video_id"].isin(ids)
    by_title = df["_k"].isin(ig_keys)
    df["match_source"] = ""
    df.loc[by_title, "match_source"] = "ig_title"
    df.loc[by_id, "match_source"] = "yt_link"          # link match wins
    df.loc[by_id & by_title, "match_source"] = "yt_link+ig_title"
    df["is_bite_reel"] = by_id | by_title

    verdicts = load_verdicts(verdicts_path)
    in_window = (df["time_published"] >= GOLD_START) & (df["time_published"] < gold_end)
    # A human verdict makes a row scoreable even outside the list's coverage.
    scoreable = in_window | df["video_id"].isin(verdicts)
    gold = df[scoreable].copy()

    n_flipped = 0
    if verdicts:
        for vid, val in verdicts.items():
            mask = gold["video_id"] == vid
            if mask.any() and bool(gold.loc[mask, "is_bite_reel"].iloc[0]) != val:
                n_flipped += 1
            gold.loc[mask, "match_source"] = "human_verdict"
        gold["is_bite_reel"] = gold.apply(
            lambda r: verdicts.get(r["video_id"], r["is_bite_reel"]), axis=1)

    gold["NEGATIVE_ASSUMED"] = ""
    assumed = ~gold["is_bite_reel"] & ~gold["video_id"].isin(verdicts)
    gold.loc[assumed, "NEGATIVE_ASSUMED"] = "assumed"

    n_pos = int(gold["is_bite_reel"].sum())
    excluded = int(((df["time_published"] >= GOLD_START) & ~scoreable
                    & (df["time_published"] < GOLD_END_FALLBACK)).sum())
    print(f"Gold window {GOLD_START:%Y-%m-%d} .. {gold_end - pd.Timedelta(days=1):%Y-%m-%d} "
          f"(end = last IG entry): {len(gold)} Shorts, {n_pos} positives "
          f"({n_pos/max(len(gold),1):.0%}), {len(gold) - n_pos} negatives")
    if excluded:
        print(f"  {excluded} later Shorts EXCLUDED from scoring — the reference list "
              f"stops at {ig_last:%Y-%m-%d}, so absence from it says nothing about them")
    if verdicts:
        print(f"  {len(verdicts)} human verdict(s) applied ({n_flipped} overrode the list)")
    unmatched = len(ids - set(df["video_id"]))
    if unmatched:
        print(f"  NOTE: {unmatched} YT link(s) in the reference file matched no Shorts row")
    print("  NOTE: the FB sheet's link-only rows cannot be joined — some assumed "
          "negatives may still be real bite reels.")

    cols = ["video_id", "time_published", "title_clean", "video_url",
            "description_source", "is_bite_reel", "match_source", "NEGATIVE_ASSUMED"]
    return gold[[c for c in cols if c in gold.columns]].sort_values("time_published")


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
def rule_hit(description) -> bool:
    if pd.isna(description) or not str(description).strip():
        return False
    text = str(description)
    return bool(_RULE_RE.search(text) or _QUOTE_LEAD_RE.match(text))


class FewShot:
    """
    Few-shot block from the confirmed positives + a sample of assumed negatives,
    served LEAVE-ONE-OUT.

    Every confirmed example lives in the gold window, so judging a gold row with
    the full block would hand the model that row's own answer and inflate recall
    on exactly the set we score. `for_row()` drops the row's own example.
    """

    def __init__(self, shorts: pd.DataFrame, gold: pd.DataFrame, n_neg: int = 12):
        lookup = shorts.set_index("video_id")

        def render(vid: str, label: str) -> str | None:
            if vid not in lookup.index:
                return None
            r = lookup.loc[vid]
            desc = str(r.get("desc_lead") or "")[:200]
            return (f'- title: "{r["title_clean"]}"'
                    + (f'\n  description: "{desc}"' if desc else "")
                    + f"\n  → {label}")

        self._examples: list[tuple[str, str]] = []  # (video_id, rendered)
        for vid in gold.loc[gold["is_bite_reel"], "video_id"]:
            line = render(vid, "BITE REEL")
            if line:
                self._examples.append((vid, line))
        negs = gold.loc[~gold["is_bite_reel"], "video_id"]
        for vid in negs.sample(n=min(n_neg, len(negs)), random_state=42):
            line = render(vid, "not a bite reel")
            if line:
                self._examples.append((vid, line))
        self._cache: dict[str, str] = {}
        self.n_pos = int(gold["is_bite_reel"].sum())
        self.ids = {vid for vid, _ in self._examples}

    def _render(self, exclude: str | None) -> str:
        lines = ["Confirmed examples:\n"]
        lines += [line for vid, line in self._examples if vid != exclude]
        lines.append("")
        return "\n".join(lines)

    def for_row(self, video_id: str) -> str:
        key = video_id if video_id in self.ids else ""
        if key not in self._cache:
            self._cache[key] = self._render(key or None)
        return self._cache[key]


VIDEO_SYSTEM_INSTRUCTION = """\
You watch a TaiwanPlus vertical short and decide whether it is a BITE REEL.

Judge the AUDIO, specifically whose voice narrates:

BOTH of these must hold for a BITE REEL:
  (a) NO reporter or anchor narrates in voiceover, AND
  (b) there IS substantive interviewee speech — an expert, official, athlete or
      member of the public speaking in their own words.

The interviewee does NOT have to fill the runtime. A short is still a bite reel if
a real soundbite is present and no reporter narrates, even when music, ambient
sound or on-screen text occupies much of the piece.

Absence of a reporter alone is NOT sufficient. These are NOT bite reels:
  - a natural-sound package: ambient audio, music and on-screen text tell the
    story, with NO interview speech at all
  - a clip whose only human audio is a brief greeting, a chant, a cheer, or a few
    incidental words — that is not a soundbite
  - a reporter narrating, even with interview clips cut into the narration

On-screen text or captions may supply context; that alone never makes a piece a
bite reel, nor does it disqualify one that contains a genuine soundbite.

Ignore the topic entirely. A serious geopolitical analysis delivered by one expert
is a bite reel; a human-interest story with a reporter narrating is not.

Return: is_bite_reel (boolean), confidence in [0,1], and a one-sentence reason that
names who speaks and says roughly how much of the runtime they carry.\
"""


def judge_video(client, model: str, title: str, video_url: str) -> tuple[bool, float, str]:
    """
    Gemini watches the YouTube video directly.

    This is the only layer that observes the thing actually being asked about —
    whether a reporter's voice narrates. Text layers infer it from metadata that
    usually does not record it, and the transcript layer is limited to the ~46%
    of Shorts that expose captions. Video input has no such gate.
    """
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=VIDEO_SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema={
            "type": "object",
            "properties": {
                "is_bite_reel": {"type": "boolean"},
                "confidence": {"type": "number"},
                "reasoning": {"type": "string"},
            },
            "required": ["is_bite_reel"],
        },
    )
    contents = types.Content(parts=[
        types.Part(file_data=types.FileData(file_uri=video_url)),
        types.Part(text=f'Vertical short title: "{title}"\n\nIs this a BITE REEL?'),
    ])
    try:
        data = generate_json(client, model, contents, config)
    except Exception as e:  # noqa: BLE001
        return False, 0.0, f"ERROR: {type(e).__name__}: {e}"
    return (bool(data.get("is_bite_reel", False)),
            float(data.get("confidence", 0.0) or 0.0),
            str(data.get("reasoning", "")))


def judge_transcript(client, model: str, title: str, transcript: str,
                     max_chars: int = 6000) -> tuple[bool, float, str]:
    """Zero-shot on the transcript. No few-shot here: the transcript states who is
    talking outright, and the confirmed examples all sit inside the scoring window."""
    from google.genai import types

    prompt = (f'Vertical short title: "{title}"\n\nTranscript:\n"""\n'
              f'{transcript[:max_chars]}\n"""\n\nIs this a BITE REEL?')
    config = types.GenerateContentConfig(
        system_instruction=TRANSCRIPT_SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema={
            "type": "object",
            "properties": {
                "is_bite_reel": {"type": "boolean"},
                "confidence": {"type": "number"},
                "reasoning": {"type": "string"},
            },
            "required": ["is_bite_reel"],
        },
    )
    try:
        data = generate_json(client, model, prompt, config)
    except Exception as e:  # noqa: BLE001
        return False, 0.0, f"ERROR: {type(e).__name__}: {e}"
    return (bool(data.get("is_bite_reel", False)),
            float(data.get("confidence", 0.0) or 0.0),
            str(data.get("reasoning", "")))


def judge_one(client, model: str, fewshot: str, title: str, desc: str) -> tuple[bool, float, str]:
    from google.genai import types

    body = f'title: "{title}"'
    body += f'\ndescription: "{desc}"' if desc else "\ndescription: (not available)"
    prompt = (f"{fewshot}\nNow judge this vertical short:\n\n{body}\n\n"
              "Is it a BITE REEL?")
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema={
            "type": "object",
            "properties": {
                "is_bite_reel": {"type": "boolean"},
                "confidence": {"type": "number"},
                "reasoning": {"type": "string"},
            },
            "required": ["is_bite_reel"],
        },
    )
    try:
        data = generate_json(client, model, prompt, config)
    except Exception as e:  # noqa: BLE001
        return False, 0.0, f"ERROR: {type(e).__name__}: {e}"
    return (bool(data.get("is_bite_reel", False)),
            float(data.get("confidence", 0.0) or 0.0),
            str(data.get("reasoning", "")))


def _run_pool(fn, indices, workers: int, desc: str) -> dict:
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(indices), desc=desc, unit="row")
    except ImportError:
        bar = None
    results = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(fn, i) for i in indices]):
            i, res = fut.result()
            results[i] = res
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    n_err = sum(1 for _, _, why in results.values() if why.startswith("ERROR:"))
    print(f"  done in {time.time() - t0:.0f}s"
          + (f"  ({n_err} API errors -> treated as False)" if n_err else ""))
    return results


def detect(shorts: pd.DataFrame, gold: pd.DataFrame, model: str, workers: int,
           rules_only: bool, transcripts: pd.DataFrame | None = None,
           use_video: bool = False, transcript_only: bool = False) -> pd.DataFrame:
    """
    Layers in increasing order of authority, each overriding the last:
      1. rule on description   — free, but only 148/450 rows have a description
      2. Gemini on the title   — metadata rarely records who narrates
      3. Gemini on the transcript — states who talks, but only ~46% expose captions
      4. Gemini on the video   — hears the narration directly, no coverage gate

    Every layer's decision is kept (`bite_reel_text`, `bite_reel_transcript`, final
    `bite_reel`) so --eval can compare methods on the exact same rows rather than
    across differently-sized subsets.
    """
    out = shorts.copy()
    desc = out["description"] if "description" in out.columns else pd.Series(dtype=object)

    out["bite_reel"] = [rule_hit(d) for d in desc]
    out["bite_reel_confidence"] = out["bite_reel"].map({True: 0.95, False: 0.0})
    out["bite_reel_source"] = out["bite_reel"].map({True: "rule", False: "none"})
    out["bite_reel_reasoning"] = ""
    n_rule = int(out["bite_reel"].sum())
    print(f"Rule layer (description patterns): {n_rule} hits "
          f"of {int(desc.notna().sum())} rows with a description")

    if transcript_only:
        # Deliberately leave every row unset rather than guessing from the title:
        # the title layer is the weakest and noisiest (it is where the run-to-run
        # churn comes from), so a blank flagged for review beats a coin flip.
        out["bite_reel"] = pd.NA
        out["bite_reel_confidence"] = pd.NA
        out["bite_reel_source"] = ""  # blank, not "none" — nothing ruled on this row
        print("Rule + title layers skipped (--transcript-only): rows without a "
              "transcript stay unset for human review.")

    client = None
    if not rules_only and not transcript_only:
        todo = out.index[~out["bite_reel"]]
        fewshot = FewShot(shorts, gold)
        print(f"Text layer (Gemini on title): judging {len(todo)} rows "
              f"(few-shot: {fewshot.n_pos} positives + sampled negatives, leave-one-out)")
        client = make_client()

        def work(i: int):
            r = out.loc[i]
            return i, judge_one(client, model, fewshot.for_row(r["video_id"]),
                                str(r.get("title_clean") or ""),
                                str(r.get("desc_lead") or ""))

        for i, (flag, conf, why) in _run_pool(work, todo, workers, "BITE REEL (title)").items():
            out.loc[i, "bite_reel"] = flag
            out.loc[i, "bite_reel_confidence"] = round(conf, 3)
            out.loc[i, "bite_reel_source"] = "gemini_title"
            out.loc[i, "bite_reel_reasoning"] = why
    elif rules_only:
        print("Gemini text layer skipped (--rules-only).")

    out["bite_reel_text"] = out["bite_reel"]  # snapshot before transcripts override
    out["has_transcript"] = False
    out["bite_reel_transcript"] = pd.NA

    if transcripts is not None and (not rules_only or transcript_only):
        tmap = (transcripts[transcripts["status"] == "ok"]
                .set_index("video_id")["transcript"].to_dict())
        out["has_transcript"] = out["video_id"].map(lambda v: v in tmap)
        todo = out.index[out["has_transcript"]]
        print(f"\nTranscript layer: judging {len(todo)} rows with a transcript "
              f"({len(todo)/len(out):.0%} coverage) — overrides the text decision")

        if client is None:
            client = make_client()

        def work_t(i: int):
            r = out.loc[i]
            return i, judge_transcript(client, model, str(r.get("title_clean") or ""),
                                       tmap[r["video_id"]])

        for i, (flag, conf, why) in _run_pool(work_t, todo, workers,
                                              "BITE REEL (transcript)").items():
            out.loc[i, "bite_reel"] = flag
            out.loc[i, "bite_reel_transcript"] = flag
            out.loc[i, "bite_reel_confidence"] = round(conf, 3)
            out.loc[i, "bite_reel_source"] = "transcript"
            out.loc[i, "bite_reel_reasoning"] = why

    if use_video and not rules_only:
        if client is None:
            client = make_client()
        todo = out.index
        print(f"\nVideo layer: Gemini watches all {len(todo)} shorts — overrides everything "
              f"(no caption gate, ~12k tokens/video)")

        def work_v(i: int):
            r = out.loc[i]
            return i, judge_video(client, model, str(r.get("title_clean") or ""),
                                  str(r.get("video_url") or ""))

        for i, (flag, conf, why) in _run_pool(work_v, todo, workers,
                                              "BITE REEL (video)").items():
            if why.startswith("ERROR:"):
                continue  # keep the text/transcript decision rather than forcing False
            out.loc[i, "bite_reel"] = flag
            out.loc[i, "bite_reel_confidence"] = round(conf, 3)
            out.loc[i, "bite_reel_source"] = "video"
            out.loc[i, "bite_reel_reasoning"] = why

    decided = out["bite_reel"].notna()
    n_flag = int(out.loc[decided, "bite_reel"].astype(bool).sum())
    print(f"\nTotal flagged: {n_flag} / {int(decided.sum())} decided "
          f"({n_flag / max(int(decided.sum()), 1):.1%})"
          + (f"; {int((~decided).sum())} left unset for human review"
             if (~decided).any() else ""))
    return out


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def write_audit(pred: pd.DataFrame, gold: pd.DataFrame, cache_dir: Path,
                out: Path, verdicts_path: Path = VERDICTS_CSV,
                excerpt_chars: int = 500) -> None:
    """
    Rows where the detector and the reference list disagree, with the transcript
    opening attached so each can be settled by reading rather than by watching.

    This is the highest-value sheet in the whole BITE REEL exercise: the gold set
    has 12 positives inferred from an IG/FB reference list that cannot be fully
    joined, so a "false positive" here is just as likely to be a missing gold
    positive as a detector error. Nothing downstream should be tuned until these
    are settled.
    """
    m = gold[["video_id", "is_bite_reel", "match_source"]].merge(pred, on="video_id", how="inner")
    m = m[m["bite_reel"].notna()]  # undecided rows are not disagreements
    disputed = m[m["is_bite_reel"].astype(bool) != m["bite_reel"].astype(bool)].copy()

    if disputed.empty:
        print("\nNo open disagreements to audit.")
        return

    def excerpt(vid: str) -> str:
        f = cache_dir / f"{vid}.json"
        if not f.exists():
            return ""
        try:
            import json
            return json.loads(f.read_text(encoding="utf-8"))["transcript"][:excerpt_chars]
        except Exception:  # noqa: BLE001
            return ""

    disputed["disagreement"] = disputed.apply(
        lambda r: "gold=NO, detector=YES" if not r["is_bite_reel"]
        else "gold=YES, detector=NO", axis=1)
    disputed["transcript_opening"] = disputed["video_id"].map(excerpt)
    disputed[VERDICT_COL] = ""

    cols = ["video_id", "time_published", "title_clean", "video_url", "disagreement",
            "is_bite_reel", "bite_reel", "bite_reel_source", "bite_reel_confidence",
            "bite_reel_reasoning", "transcript_opening", VERDICT_COL]
    out.parent.mkdir(parents=True, exist_ok=True)
    disputed[[c for c in cols if c in disputed.columns]].to_csv(
        out, index=False, encoding="utf-8-sig")

    n_gold_no = int((~disputed["is_bite_reel"].astype(bool)).sum())
    print(f"\nSaved audit sheet: {out}  ({len(disputed)} open disagreement(s): "
          f"{n_gold_no} the detector flagged but the list didn't, "
          f"{len(disputed) - n_gold_no} the list has but the detector missed)")

    # Seed the human-owned verdicts file: append only rows it has never seen, so
    # existing decisions can never be clobbered by a re-run.
    seed_verdicts(disputed, verdicts_path)
    print(f"  Record decisions in {verdicts_path.name} (TRUE/FALSE in {VERDICT_COL}) — "
          "mostly readable from transcript_opening without opening the video.")


def seed_verdicts(disputed: pd.DataFrame, verdicts_path: Path) -> None:
    existing = pd.DataFrame(columns=["video_id", "title_clean", VERDICT_COL, "note"])
    if verdicts_path.exists():
        try:
            existing = pd.read_csv(verdicts_path)
        except Exception:  # noqa: BLE001 — never destroy a file we cannot parse
            print(f"  WARNING: could not read {verdicts_path.name}; leaving it untouched")
            return

    new = disputed[~disputed["video_id"].isin(existing.get("video_id", pd.Series(dtype=object)))]
    if new.empty:
        return
    add = pd.DataFrame({
        "video_id": new["video_id"].values,
        "title_clean": new["title_clean"].values if "title_clean" in new else "",
        VERDICT_COL: "",
        "note": "",
    })
    verdicts_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([existing, add], ignore_index=True).to_csv(
        verdicts_path, index=False, encoding="utf-8-sig")
    print(f"  Added {len(add)} row(s) awaiting a verdict to {verdicts_path.name} "
          f"({len(existing)} already recorded)")


def prf(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and (prec + rec) else float("nan")
    return {"n": len(y_true), "pos": int(y_true.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1}


def evaluate(pred: pd.DataFrame, gold: pd.DataFrame) -> None:
    cols = ["video_id", "bite_reel", "bite_reel_text", "bite_reel_source",
            "has_transcript", "title_clean"]
    m = gold[["video_id", "is_bite_reel", "description_source"]].merge(
        pred[[c for c in cols if c in pred.columns]], on="video_id", how="inner")

    # Undecided rows (--transcript-only leaves them NA) must be excluded, not coerced:
    # `pd.NA.astype(bool)` is True and would silently become a false positive.
    undecided = m["bite_reel"].isna()
    if undecided.any():
        print(f"\n{int(undecided.sum())} of {len(m)} gold rows left undecided "
              f"(no transcript) — excluded from the scores below, which therefore "
              f"describe only the {int((~undecided).sum())} rows the detector ruled on.")
        m = m[~undecided].reset_index(drop=True)

    y_true = m["is_bite_reel"].astype(bool)
    y_pred = m["bite_reel"].astype(bool)
    has_desc = m["description_source"].fillna("none").ne("none")
    has_tr = m["has_transcript"].astype(bool) if "has_transcript" in m else pd.Series(False, index=m.index)

    span = pd.to_datetime(gold["time_published"], errors="coerce")
    print("\n" + "=" * 72)
    print(f"BITE REEL detection vs gold ({span.min():%Y-%m-%d} .. {span.max():%Y-%m-%d}, "
          f"n={len(m)})")
    print("=" * 72)
    rows = [{"subset": "all", **prf(y_true, y_pred)},
            {"subset": "with description", **prf(y_true[has_desc], y_pred[has_desc])},
            {"subset": "no description", **prf(y_true[~has_desc], y_pred[~has_desc])}]
    if has_tr.any():
        rows += [{"subset": "with transcript", **prf(y_true[has_tr], y_pred[has_tr])},
                 {"subset": "no transcript", **prf(y_true[~has_tr], y_pred[~has_tr])}]
    print(pd.DataFrame(rows).to_string(index=False,
                                       float_format=lambda x: f"{x:.3f}"))

    # Head-to-head on identical rows — the only fair comparison between methods.
    has_video = (m["bite_reel_source"] == "video") if "bite_reel_source" in m else pd.Series(False, index=m.index)
    has_text = "bite_reel_text" in m.columns and m["bite_reel_text"].notna().any()
    if not has_text:
        pass  # --transcript-only: no text decision to compare against
    elif has_video.any():
        print(f"\n--- all methods, on all {len(m)} scoreable rows ---")
        rows = [{"method": "text (rule+title)",
                 **prf(y_true, m["bite_reel_text"].astype(bool))}]
        if "bite_reel_transcript" in m.columns and m["bite_reel_transcript"].notna().any():
            tr_only = m["bite_reel_transcript"].notna()
            blended = m["bite_reel_text"].astype(bool).where(
                ~tr_only, m["bite_reel_transcript"].fillna(False).astype(bool))
            rows.append({"method": "text + transcript", **prf(y_true, blended)})
        rows.append({"method": "video (Gemini watches)", **prf(y_true, y_pred)})
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    elif has_tr.any() and "bite_reel_text" in m.columns:
        print(f"\n--- text vs transcript, on the {int(has_tr.sum())} rows that have "
              f"a transcript ---")
        head = pd.DataFrame([
            {"method": "text (rule+title)", **prf(y_true[has_tr], m.loc[has_tr, "bite_reel_text"].astype(bool))},
            {"method": "transcript", **prf(y_true[has_tr], y_pred[has_tr])},
        ])
        print(head.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if has_tr.any() or has_video.any():
        print("\nNOTE: precision here is a LOWER bound — negatives are only 'not on the "
              "IG/YT list', which stops at its last entry and omits the unjoinable FB "
              "rows. Read the false positives' reasoning before believing the number; "
              "record decisions in bite_reels_verdicts.csv and re-run.")

    fn = m[y_true & ~y_pred]
    fp = m[~y_true & y_pred]
    if len(fn):
        print(f"\nMissed positives ({len(fn)}):")
        for r in fn.itertuples():
            print(f"  - {str(r.title_clean)[:70]}")
    if len(fp):
        print(f"\nFalse positives ({len(fp)}) — check these against the FB sheet; "
              f"some may be real bite reels the gold set could not confirm:")
        for r in fp.itertuples():
            print(f"  - [{r.bite_reel_source}] {str(r.title_clean)[:70]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--shorts", type=Path, default=SHORTS_CSV)
    p.add_argument("--xlsx", type=Path, default=BITE_XLSX)
    p.add_argument("--build-gold", action="store_true",
                   help="write the ground-truth CSV and stop")
    p.add_argument("--eval", action="store_true", help="score predictions against the gold set")
    p.add_argument("--rules-only", action="store_true", help="no Gemini calls")
    p.add_argument("--transcripts", type=Path, default=TRANSCRIPTS_CSV,
                   help="transcript CSV from fetch_shorts_transcripts.py "
                        "(skipped silently if absent)")
    p.add_argument("--no-transcripts", action="store_true",
                   help="text layers only — the pre-transcript baseline")
    p.add_argument("--video", action="store_true",
                   help="add the video layer: Gemini watches each YouTube short. "
                        "Works where captions are disabled; ~12k tokens/video")
    p.add_argument("--transcript-only", action="store_true",
                   help="judge ONLY rows that have a transcript; leave the rest "
                        "unset (bite_reel=NA) for human review instead of guessing "
                        "from the title")
    p.add_argument("--scope", choices=["all", "gold"], default="all",
                   help="gold = only the evaluation window (cheaper eval runs)")
    p.add_argument("--since", default=None,
                   help="only judge Shorts published on/after this date. Use for new "
                        "months the reference list never covered, e.g. --since 2026-06-01")
    p.add_argument("--until", default=None, help="only judge Shorts published before this date")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gold-out", type=Path, default=GOLD_CSV)
    p.add_argument("--out", type=Path, default=OUT_CSV)
    p.add_argument("--audit-out", type=Path,
                   default=PROJECT_ROOT / "data" / "shorts" / "bite_reels_audit.csv",
                   help="--eval only: disagreements + transcript excerpts to adjudicate")
    args = p.parse_args()

    if not args.shorts.exists():
        sys.exit(f"ERROR: {args.shorts} not found — run build_shorts_dataset.py first")

    shorts = pd.read_csv(args.shorts)
    gold = build_gold(shorts, args.xlsx)

    args.gold_out.parent.mkdir(parents=True, exist_ok=True)
    gold.to_csv(args.gold_out, index=False, encoding="utf-8-sig")
    print(f"Saved gold: {args.gold_out}")
    if args.build_gold:
        return

    if args.scope == "gold":
        shorts = shorts[shorts["video_id"].isin(gold["video_id"])].reset_index(drop=True)
        print(f"Scope: gold window only ({len(shorts)} rows)")
    if args.since or args.until:
        ts = pd.to_datetime(shorts["time_published"], errors="coerce")
        if args.since:
            shorts = shorts[ts >= pd.Timestamp(args.since)]
        if args.until:
            shorts = shorts[pd.to_datetime(shorts["time_published"], errors="coerce")
                            < pd.Timestamp(args.until)]
        shorts = shorts.reset_index(drop=True)
        print(f"Scope: {args.since or 'start'} .. {args.until or 'end'} "
              f"({len(shorts)} rows)")
        if shorts.empty:
            sys.exit("Nothing in scope.")

    transcripts = None
    if not args.no_transcripts:
        if args.transcripts.exists():
            transcripts = pd.read_csv(args.transcripts)
        else:
            print(f"NOTE: {args.transcripts.name} not found — text layers only. "
                  "Run fetch_shorts_transcripts.py to enable the transcript layer.")

    print()
    pred = detect(shorts, gold, args.model, args.workers, args.rules_only,
                  transcripts, use_video=args.video,
                  transcript_only=args.transcript_only)

    keep = ["video_id", "time_published", "title_clean", "video_url", "description_source",
            "has_transcript", "bite_reel", "bite_reel_text", "bite_reel_transcript",
            "bite_reel_confidence", "bite_reel_source", "bite_reel_reasoning"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pred[[c for c in keep if c in pred.columns]].to_csv(
        args.out, index=False, encoding="utf-8-sig")
    print(f"Saved: {args.out}")

    if args.eval:
        evaluate(pred, gold)
        write_audit(pred, gold, CACHE_DIR, args.audit_out)


if __name__ == "__main__":
    main()
