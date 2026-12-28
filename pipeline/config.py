"""
Pipeline-wide constants: BigQuery coordinates, the output schema, and the
newscast-title patterns.

Everything here is data, not behaviour, so the stage modules can be read without
chasing values around, and so a Cloud Run deployment can override the few things
that differ per environment through env vars rather than a code edit.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The pipeline reuses the inference/prompt code in `scripts/`, which is a plain
# directory of top-level modules importing each other by bare name. Put both on
# the path once, here, so every stage module can `from distilbert_infer import
# ...` exactly the way those scripts already do.
for _p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# --- BigQuery -------------------------------------------------------------
# The GCP project is not written in the code (this repo is public). Locally it
# comes from `.env` (git-ignored); the Cloud Run Job sets it as an env var.
# Empty here does not fail on import, so tests that never touch BigQuery still
# run; `require_project()` stops the run before the first query instead.
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # python-dotenv absent: env vars only
    pass

GCP_PROJECT = os.environ.get("GCP_PROJECT", "")


def require_project() -> str:
    if not GCP_PROJECT:
        sys.exit("ERROR: GCP_PROJECT is not set. Put GCP_PROJECT=<project-id> in .env "
                 "(local) or set it on the Cloud Run Job.")
    return GCP_PROJECT


BQ_DATASET = os.environ.get("BQ_DATASET", "youtube_channel_summary")
SOURCE_TABLE = os.environ.get("BQ_SOURCE_TABLE", "video_news_livestream")
TARGET_TABLE = os.environ.get("BQ_TARGET_TABLE", "video_news_category")
# The program dimension — one row per video across ALL THREE channels, so that
# `program` performance can be queried without going through the label table
# (which by design holds only classifiable news-channel rows).
PROGRAM_TABLE = os.environ.get("BQ_PROGRAM_TABLE", "video_program")
PROGRAM_OVERRIDE_TABLE = os.environ.get("BQ_PROGRAM_OVERRIDE_TABLE",
                                        "video_program_override")

# Every category a video is substantially about (1-3 per video) — see topics.py.
TOPICS_TABLE = os.environ.get("BQ_TOPICS_TABLE", "video_news_topics")

# Every Short ever listed in the workbook's `shorts` sheet, refreshed monthly
# from the workbook (yt_shorts_bq.py). It lags — the month being run is usually
# not in it yet — so a fresher list is unioned in on top: the weekly API pull
# below (from v13), or the month's `_shorts.csv` on the old GCS path.
YT_SHORTS_TABLE = os.environ.get("BQ_YT_SHORTS_TABLE",
                                 f"{GCP_PROJECT}.social_hub.yt_shorts")

# The weekly API pull (Cloud Run Job `yt-weekly`, source in
# news_youtube_scrape/cloudrun_yt_weekly): one row per video on the news-dept
# channels with title / tags / description and the Analytics creatorContentType.
# `--from-bq` reads both the text and the Shorts list here — see bq_inputs.py.
YT_METADATA_TABLE = os.environ.get("BQ_YT_METADATA_TABLE",
                                   f"{GCP_PROJECT}.YouTube_data.video_metadata")


def source_ref() -> str:
    return f"{GCP_PROJECT}.{BQ_DATASET}.{SOURCE_TABLE}"

def target_ref() -> str:
    return f"{GCP_PROJECT}.{BQ_DATASET}.{TARGET_TABLE}"

def program_ref() -> str:
    return f"{GCP_PROJECT}.{BQ_DATASET}.{PROGRAM_TABLE}"

def topics_ref() -> str:
    return f"{GCP_PROJECT}.{BQ_DATASET}.{TOPICS_TABLE}"

def program_override_ref() -> str:
    return f"{GCP_PROJECT}.{BQ_DATASET}.{PROGRAM_OVERRIDE_TABLE}"

# The source table carries three channels; the news channel is classified, plus
# the Shorts of `Taiwan Explained`. Livestream rows are full newscasts.
NEWS_CHANNEL = "TaiwanPlus News"
# Channels whose SHORTS are classified. Horizontal video stays news-channel only:
# `Taiwan Explained` started posting Shorts in 2026-09 (Generation Why cut-downs),
# but its long episodes are a separate show and are still not classified.
# The channel (UComl1gAjeqAAiRR6s3ae73w) was renamed to `TaiwanPlus Explains`
# between 2026-10-06 and 2026-11-05, and BigQuery rewrites the display name on
# every row, history included. The filter is by name, so the rename silently
# dropped all of its Shorts. The old name is kept in case it is ever reverted.
SHORTS_CHANNELS = (NEWS_CHANNEL, "TaiwanPlus Explains", "Taiwan Explained by TaiwanPlus")

# Source data starts here — the table is not a full history. Anything earlier
# lives only in the workbook, so a request for an earlier month is an error
# rather than a silently empty run.
SOURCE_TABLE_START = "2025-12-31"

# --- output schema --------------------------------------------------------
# One row per video_id (upserted, never appended). `run_date` is therefore
# "last written", not "produced at".
OUTPUT_COLUMNS = [
    "video_id",        # STRING   join key, unique
    "new_category",    # STRING   internal class name (see label_encoder.pkl)
    "confidence",      # FLOAT    top-1 softmax (DistilBERT) or Gemini's stated confidence
    "source",          # STRING   which model decided — see SOURCE_* below
    "bite_reel",       # BOOL     Shorts only; NULL elsewhere and when undetermined
    "model_version",   # STRING   what produced it, for drift attribution
    "run_date",        # DATE     when this row was last written
]

SOURCE_DISTILBERT = "distilbert"       # cascade, confident enough to keep
SOURCE_CASCADE_GEMINI = "cascade_gemini"  # cascade, escalated on low confidence
SOURCE_SHORTS_GEMINI = "shorts_gemini"    # Shorts path, always Gemini

MODEL_DIR = PROJECT_ROOT / "models" / "improved_model_distilbert"
WEIGHTS = MODEL_DIR / "model.safetensors"
_FINGERPRINT_FILE = MODEL_DIR / "weights.sha256"


def weights_fingerprint() -> str:
    """
    First 12 hex chars of the weights' SHA-256 — the answer to "which model
    produced this row?".

    A hand-maintained version string is not an answer: it is a label someone
    remembered to bump. Retraining and forgetting to edit the string makes every
    old row indistinguishable from every new one, and the drift query it exists
    to serve silently compares two different models as if they were one.
    Hashing the file cannot be forgotten.

    The image bakes the digest into `weights.sha256` at build time so a Cloud Run
    Job does not re-hash 257 MB on every execution; locally it is computed once
    per process.
    """
    if _FINGERPRINT_FILE.exists():
        return _FINGERPRINT_FILE.read_text().strip()[:12]
    if not WEIGHTS.exists():
        return "no-weights"
    import hashlib
    return hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()[:12]


# Identifies what produced a row, so a drift query can separate a real
# distribution shift from "we swapped the model".
#
# Per-source, NOT one global string: the two paths do not involve the same
# models, and naming a model that never touched a row is simply false. A
# `shorts_gemini` row carrying a DistilBERT fingerprint would make a query like
# "what did fingerprint X produce?" return rows that model never saw.
#
#   distilbert      DistilBERT alone decided.
#   cascade_gemini  BOTH count — DistilBERT decided to escalate (its weights
#                   determine *which* rows Gemini ever sees), Gemini decided the
#                   label. Change either and the output changes.
#   shorts_gemini   Gemini alone; DistilBERT is not in this path at all.
def _gemini_tag() -> str:
    # e.g. gemini-4-hydrogen-low-5shot. The thinking level changes the output
    # (Hydrogen high vs low: 0.7956 vs 0.8075), so it is part of the identity.
    level = f"-{GEMINI_THINKING_LEVEL}" if GEMINI_THINKING_LEVEL else ""
    return f"{GEMINI_MODEL}{level}-{GEMINI_SHOTS}shot"


def model_version_for(source: str) -> str:
    """`source` -> the models that actually produced that row."""
    if os.environ.get("MODEL_VERSION"):        # explicit override wins (backfills)
        return os.environ["MODEL_VERSION"]
    db = f"distilbert-{weights_fingerprint()}"
    return {
        SOURCE_DISTILBERT: db,
        SOURCE_CASCADE_GEMINI: f"{db}+{_gemini_tag()}",
        SOURCE_SHORTS_GEMINI: _gemini_tag(),
    }.get(source, f"{db}+{_gemini_tag()}")


def _default_model_version() -> str:
    """Whole-pipeline descriptor, for the run banner only — never written to a row."""
    return f"distilbert-{weights_fingerprint()}+{_gemini_tag()}"

# --- classification routing ----------------------------------------------
CASCADE_THRESHOLD = 0.80   # below this, the cascade escalates to Gemini
# Same env vars and defaults as scripts/gemini_classify.py, which applies them
# to every call. Until 2026-12-15 this said gemini-3.5-flash, which Google
# retired on 2026-10-08 and silently served as gemini-3.6-flash — so rows from
# the 2026-10 and 2026-11 runs carry a model_version naming 3.5-flash.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_THINKING_LEVEL = os.environ.get("GEMINI_THINKING_LEVEL", "low").strip() or None
GEMINI_SHOTS = 5
GEMINI_WORKERS = 8

# Resolved last: it reads GEMINI_SHOTS above. An explicit MODEL_VERSION env var
# still wins, which is what the 2026-01..06 backfill used to mark itself.
MODEL_VERSION = os.environ.get("MODEL_VERSION") or _default_model_version()

# --- newscast detection ---------------------------------------------------
# Full bulletins (`What's Up Taiwan`, `TaiwanPlus News`, `Here's What Happened`)
# are the only rows excluded from classification — measured: those three programs
# have NewCategory filled on 0% of their rows, while every other program is
# classified (Zoom In Zoom Out 78%, Correspondents 92%, DC Insiders 100%).
#
# The `program` column encoding this is hand-filled and absent from BigQuery, so
# it is reconstructed from the title. Measured 0.9989 against the 15,235 workbook
# rows that have `program` — 4 false positives and 12 false negatives, and a
# read of all 16 shows most of them to be the *column* being wrong rather than
# the rules (titles reading `What's Up Taiwan – News at 14:00` filed under
# `Zoom In Zoom Out`, `Sports Weekly Episode 7` filed under `TaiwanPlus News`).
#
# Two signals, because neither alone suffices:
#   1. the show brand in the title — but curly apostrophes and abbreviated
#      months make brand matching alone miss ~29% of bulletins;
#   2. a broadcast slug at the END of the title: either a time
#      (`18:00, June 4, 2025` / `1800, July 21, 2025`) or a date set off from
#      the headline (`– July 17, 2026`, `?? Aug. 27, 20`).
#
# Month alternatives are explicitly bounded rather than `May[a-z]*`, which
# matched "2026 Mayoral Races" and dropped a real news clip.
_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
          r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
          r"Nov(?:ember)?|Dec(?:ember)?)\b")

NEWSCAST_SHOW_RE = re.compile(r"What.s Up Taiwan|Here.s What Happened", re.I)
NEWSCAST_TIMESTAMP_RE = re.compile(r"(\d{1,2}:\d{2}|\b\d{4}\b)\s*,?\s*" + _MONTH, re.I)

# A trailing date only counts as a broadcast slug when it carries a year or is
# separated from the headline by punctuation (or the ⏰ the titles use). A bare
# date inside a headline — "Kick Off June 1", "Oct. 7 Attacks", "May 1 Labor
# Day" — is a story about a date, not a bulletin for one. Without this guard the
# filter dropped 38 real news clips.
#
# The slug is typed by hand, and from 2026-09 it drifted: `Sept. 21 2026`,
# `Sept.16 2026`, `Sept .28 2026`, `Oct..2, 2026`. Requiring the comma let 27
# bulletins into the label table before anyone noticed. A year without a comma
# must be a spaced `20xx`, so that `Nov. 2026` is not read as day 20, year 26.
_DAY = r"[\s.]+\d{1,2}"
_YEAR = r"(?:\s*,\s*\d{2,4}|\s+20\d\d)"
NEWSCAST_DATE_RE = re.compile(
    r"(?P<sep>[–\-—,:]|[^\x00-\x7f｜|])?\s*" + _MONTH + _DAY +
    r"(?P<yr>" + _YEAR + r")?\s*$", re.I)
# The same slug in front: `Aug 7, 2026 - Headline`. Year and dash both required.
NEWSCAST_LEAD_DATE_RE = re.compile(
    r"^\s*" + _MONTH + _DAY + _YEAR + r"\s*[–\-—]", re.I)
NEWSCAST_DATE_TAIL = 26  # chars of the (de-suffixed) title the date must sit in

BRAND_SUFFIX_RE = re.compile(r"[｜|]\s*TaiwanPlus News\s*$", re.I)

# Branded shows, identified by their title suffix. Everything that is not a
# bulletin and not one of these is a plain news clip (`新聞短片`) — measured
# 0.9949 against the 12,630 classifiable workbook rows. The residual is titles
# with nothing to go on (`others`, `Exclusive`), which stay as 新聞短片.
#
# `program` is hand-filled in the workbook and absent from BigQuery, and the
# container has no workbook, so a scheduled run has to derive it. Where the
# operator later corrects a value in the workbook, that correction wins: the
# upsert does not overwrite existing rows.
SHOW_PROGRAMS = [
    ("Zoom In Zoom Out", r"Zoom In Zoom Out"),
    ("Correspondents", r"Correspondents"),
    ("DC Insiders", r"DC Insiders"),
    ("Sports Weekly", r"Sports Weekly"),
    ("Game On Taiwan", r"Game On,? Taiwan"),
    ("In Case You Missed It", r"In Case You Missed It"),
    ("Getting Pacific", r"Getting Pacific"),
    ("Finding Formosa", r"Finding Formosa"),
    ("Generation Why", r"Generation Why"),  # from 2026-09, Taiwan Explained
    ("Taiwan Unfiltered", r"Taiwan Unfiltered"),  # from 2026-10-22, Taiwan Explained
]
DEFAULT_PROGRAM = "新聞短片"

# NOTE: there is deliberately NO video-length rule. Bulletins run 901s/1621s,
# but so do `Zoom In Zoom Out` (median 901s) and `DC Insiders` (1621s), which
# must be classified. A length cutoff at any value below 901 discarded 433
# classifiable rows, including an 8.5-minute feature interview.

# --- splitting the bulletins apart (analysis only, never classification) ----
# `is_newscast` answers "exclude this row?", which is all the classifier needs.
# Performance analysis needs more: the three bulletins are the channel's biggest
# branded shows and have to be told apart. They are, by LENGTH — 901s for the
# 15-minute `What's Up Taiwan`, 1621s for the 27-minute `TaiwanPlus News`
# (402/404 and 203/206 on 2026 workbook rows).
#
# This does NOT contradict the note above. That note forbids length as a way to
# decide *whether* a row is a bulletin; here the row is already known to be one
# (is_newscast matched) and the branded shows have already been claimed by
# SHOW_PROGRAMS, so `Zoom In Zoom Out` at 901s can never reach this rule.
NEWSCAST_HWH_RE = re.compile(r"Here.s What Happened", re.I)
NEWSCAST_LONG_MIN = 1300  # midpoint-ish between the 901s and 1621s formats

# Programs whose rows never get classified, listed for the analysis side only.
NEWSCAST_PROGRAMS = ("What's Up Taiwan", "TaiwanPlus News", "Here's What Happened")

# NOTE: `program` is derived from the TITLE ALONE — never from the channel.
# `Taiwan Explained by TaiwanPlus` looks like it should mean `Finding Formosa`,
# but of its 25 rows in 2026 only 13 are: 3 are `Zoom In Zoom Out` (which say so
# in the title) and 9 are ordinary news clips. Adding a channel rule moved 2026
# accuracy from 0.9944 DOWN to 0.9922. Titles that give nothing to go on are
# handled by the override table, not by guessing from the channel.

# --- paths ----------------------------------------------------------------
WORKBOOK = PROJECT_ROOT / "data" / "2024-2026新聞YT list.xlsx"
SHORTS_SHEET = "shorts"
TRAIN_CSV = PROJECT_ROOT / "data" / "splits" / "train.csv"
OUT_DIR = PROJECT_ROOT / "results" / "monthly"
