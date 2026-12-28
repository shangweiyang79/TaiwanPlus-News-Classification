"""
Stage 2 — Enrich + Filter: reconstruct the two columns BigQuery lacks, drop the
rows that must not be classified, and assemble each row's model input.

`program` and `type` are hand-filled columns in the workbook and exist nowhere
in BigQuery. `program` is recoverable from the title; `type` is not recoverable
from anything the pipeline can see, so it is supplied by the operator.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from . import config as C
from distilbert_infer import clean_tag, clean_title  # noqa: E402  — path set in config
from build_shorts_dataset import (  # noqa: E402
    description_hashtags, lead, strip_boilerplate,
)


# ---------------------------------------------------------------- program ---
def has_broadcast_date(title: str) -> bool:
    """A date acting as a bulletin's broadcast slug, not a date inside a headline."""
    core = C.BRAND_SUFFIX_RE.sub("", title).strip()
    if C.NEWSCAST_LEAD_DATE_RE.search(core):
        return True
    tail = core[-C.NEWSCAST_DATE_TAIL:] if len(core) > C.NEWSCAST_DATE_TAIL else core
    m = C.NEWSCAST_DATE_RE.search(tail)
    return bool(m and (m.group("yr") or m.group("sep")))


def is_newscast(title) -> bool:
    """
    True for full bulletins — the only rows excluded from labelling.

    Reconstructed from the title because `program` is not in BigQuery. Scored
    0.9989 against the 15,235 workbook rows that have `program` (FP 4, FN 12);
    reading all 16 disagreements, most are the column being wrong rather than
    the rules. See config for what each signal is and why length is not one.
    """
    t = "" if pd.isna(title) else str(title)
    return bool(C.NEWSCAST_SHOW_RE.search(t)
                or C.NEWSCAST_TIMESTAMP_RE.search(t)
                or has_broadcast_date(t))


def classifiable_mask(df: pd.DataFrame) -> pd.Series:
    return ~df["video_title"].map(is_newscast)


def derive_program(title) -> str:
    """Branded show from the title, else the plain-news-clip default (0.9949)."""
    t = "" if pd.isna(title) else str(title)
    for name, pat in C.SHOW_PROGRAMS:
        if re.search(pat, t, re.I):
            return name
    return C.DEFAULT_PROGRAM


# ------------------------------------------------------------------- type ---
# An 11-character YouTube id. Used to find the id column by content rather than
# by name: the Shorts list comes from Studio while the tags/description feed
# comes from the Data API, so the two do not share a header convention, and
# hard-coding one name breaks silently the first time Studio's export changes.
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def _ids_from_export(path: Path) -> set[str]:
    if not path.exists():
        sys.exit(f"ERROR: --shorts-export not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")

    best, best_hits = None, 0
    for col in df.columns:
        vals = df[col].dropna().astype(str).str.strip()
        hits = int(vals.map(lambda v: bool(_VIDEO_ID_RE.match(v))).sum())
        if hits > best_hits:
            best, best_hits = col, hits

    if best is None or best_hits < max(1, len(df) // 2):
        sys.exit(f"ERROR: no video-id column found in {path.name} "
                 f"(columns: {', '.join(map(str, df.columns))})")
    ids = {v for v in df[best].dropna().astype(str).str.strip() if _VIDEO_ID_RE.match(v)}
    print(f"  shorts list: {len(ids)} id(s) from {path.name} (column {best!r})")
    return ids


def load_shorts_ids(workbook: Path = C.WORKBOOK,
                    shorts_export: Path | None = None,
                    extra_ids: set[str] | None = None) -> set[str]:
    """
    Which video_ids are Shorts.

    Neither the BigQuery metrics table nor the Data API's video fields
    distinguish a vertical Short from an ordinary clip: duration overlaps almost
    completely (1704 of 2574 ordinary 2026 videos are <=181s), 影片品質 is `hd`
    everywhere and 分類ID is `25` everywhere.

    The **Analytics API** can: its `creatorContentType` dimension. From v13 the
    weekly `yt-weekly` job records it and `--from-bq` passes that list in as
    `extra_ids` (bq_inputs.fetch_shorts_ids). Before that the list came from a
    Studio / API export each month.

    Accepted sources, unioned:
      * `extra_ids` — the weekly API pull ∪ `yt_shorts` (`--from-bq`);
      * the workbook's `shorts` sheet (`ID` column) — the editor's own list;
      * an export of the month's Shorts (`--shorts-export`), any column of ids.
    """
    ids: set[str] = set(extra_ids or ())

    if shorts_export is not None:
        ids |= _ids_from_export(shorts_export)

    if workbook is not None and workbook.exists():
        try:
            sheet = pd.read_excel(workbook, sheet_name=C.SHORTS_SHEET, usecols=["ID"])
            # One ID in this sheet carries a leading space; unstripped it silently
            # fails to join and the row is classified down the wrong path.
            sheet_ids = set(sheet["ID"].dropna().astype(str).str.strip()) - {""}
            print(f"  shorts list: {len(sheet_ids)} id(s) from the `{C.SHORTS_SHEET}` sheet")
            ids |= sheet_ids
        except (ValueError, KeyError) as exc:
            print(f"  WARNING: could not read the `{C.SHORTS_SHEET}` sheet ({exc})")

    if not ids:
        print("  WARNING: no Shorts list available — every row will be treated as "
              "horizontal video and sent through the cascade")
    return ids


def resolve_type(df: pd.DataFrame, shorts_ids: set[str]) -> pd.Series:
    """`Shorts` for ids on the operator's list, `video` otherwise."""
    vid = df["video_id"].astype(str).str.strip()
    return pd.Series(["Shorts" if v in shorts_ids else "video" for v in vid], index=df.index)


def scope_to_channels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Off the news channel, keep Shorts only.

    `Taiwan Explained` began posting Shorts in 2026-09 and those are classified
    like any other Short. Its long episodes (`Finding Formosa`, `Generation Why`)
    are not: they were never in the classifier's scope, and taking them in would
    change what `video_news_category` means for horizontal video.
    """
    keep = (df["channel_display_name"] == C.NEWS_CHANNEL) | (df["type"] == "Shorts")
    if (~keep).any():
        print(f"  off-channel horizontal videos dropped: {int((~keep).sum())}")
    return df.loc[keep].copy()


# ------------------------------------------------------------------- text ---
def assemble_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-row model input, different for each path because they were measured
    separately.

    Horizontal: `clean_title + clean_tag` — the exact training recipe. Tags come
    from the Data API pull's 標籤, which is the same data as the workbook `Tag`
    it was trained on, minus the channel SEO block that the curated column never
    contained. The description is deliberately NOT used here: it would change
    DistilBERT's input distribution and require retraining to exploit.

    Shorts: title + tags + description hashtags + description lead. Measured best
    of the variants (0.816 vs 0.763 for title-only on DistilBERT); Gemini, which
    actually runs this path, is at ceiling either way. The description hashtags
    matter most — editors write a topical block (`#NVIDIA #GTC #AI`) at the end
    of a ~1160-char description, which a lead-only extract truncates away.
    """
    out = df.copy()
    out["title_clean"] = out["video_title"].map(
        lambda t: re.sub(r"\s+", " ", clean_title(t)).strip())
    out["Tag"] = out["yt_tags"].map(strip_boilerplate).map(clean_tag).fillna("")
    out["desc_tags"] = out["yt_description"].map(description_hashtags)
    out["desc_lead"] = out["yt_description"].map(lead)

    def join(*parts) -> str:
        return re.sub(r"\s+", " ", " ".join(str(p) for p in parts if p and not pd.isna(p))).strip()

    # Two shapes of the same tags, deliberately: `Tag` is space-joined because
    # that is what DistilBERT was trained on; `tag_list` keeps each tag whole
    # because "Cross-Strait Relations" must not become three tokens downstream.
    out["tag_list"] = out["yt_tags"].map(
        lambda v: [t.strip() for t in strip_boilerplate(v).split(",") if t.strip()])
    # A Short is always 新聞短片, even a show cut-down (`... | Generation Why`):
    # that is how editors label all 599 workbook Shorts. See program.py.
    types = out["type"] if "type" in out else pd.Series("video", index=out.index)
    out["program"] = [C.DEFAULT_PROGRAM if ty == "Shorts" else derive_program(t)
                      for t, ty in zip(out["video_title"], types)]
    out["text_video"] = [join(t, g) for t, g in zip(out["title_clean"], out["Tag"])]
    out["text_shorts"] = [join(t, g, h, d) for t, g, h, d in zip(
        out["title_clean"], out["Tag"], out["desc_tags"], out["desc_lead"])]
    return out


# -------------------------------------------------------------------- run ---
def run(df: pd.DataFrame, *, workbook: Path = C.WORKBOOK,
        shorts_export: Path | None = None,
        require_shorts_list: bool = True,
        extra_shorts_ids: set[str] | None = None) -> pd.DataFrame:
    print("[2/4] ENRICH + FILTER")
    if df.empty:
        return df

    n0 = len(df)
    keep = classifiable_mask(df)
    dropped = df.loc[~keep]
    df = df.loc[keep].copy()
    print(f"  newscasts / show segments dropped: {n0 - len(df)} of {n0}")
    if len(dropped):
        sample = dropped["video_title"].head(3).tolist()
        for s in sample:
            print(f"    - {str(s)[:78]}")

    shorts_ids = load_shorts_ids(workbook, shorts_export, extra_shorts_ids)
    if not shorts_ids and require_shorts_list:
        sys.exit("ERROR: no Shorts list resolved (no --shorts-export, and no "
                 f"readable `{C.SHORTS_SHEET}` sheet at {workbook}).\n"
                 "       Continuing would route every Short through the horizontal\n"
                 "       cascade — the wrong model for them, with nothing in the\n"
                 "       output to show it happened. Nothing was written.\n"
                 "       Pass --allow-no-shorts-list to override deliberately.")

    df["type"] = resolve_type(df, shorts_ids)
    df = scope_to_channels(df)
    counts = df["type"].value_counts().to_dict()
    print(f"  routing: {counts.get('video', 0)} horizontal, {counts.get('Shorts', 0)} Shorts")
    if counts.get("Shorts", 0) == 0 and len(df):
        print("  NOTE: no Shorts this month. If that looks wrong, the list covers "
              "other months but not this one — those Shorts are now going through "
              "the horizontal cascade, which is the wrong path.")
    return assemble_text(df)
