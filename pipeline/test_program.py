"""
Regression tests for full program attribution.

Two things here are load-bearing and easy to break by "tidying up":

  1. the branded shows must be claimed BEFORE the bulletin length rule, or
     `Zoom In Zoom Out` (901s) becomes `What's Up Taiwan` and `DC Insiders`
     (1621s) becomes `TaiwanPlus News`;
  2. the channel must NOT be used to guess a program. It looks like an
     improvement and measures as a regression (0.9944 -> 0.9922).

    python -m pytest pipeline/test_program.py -q
    python pipeline/test_program.py            # no pytest needed
"""

from __future__ import annotations

import sys

from pipeline import config as C
from pipeline.program import derive_program_full

# (title, video_length, expected). Real workbook rows.
CASES = [
    # --- bulletins, split by runtime ---------------------------------------
    ("Lai, Xi Give Contrasting New Year's Speeches - Jan. 1, 2026", 901,
     "What's Up Taiwan"),
    ("Competing With TSMC for Resources, What’s Up Taiwan –News at 10:00, Jun. 27, 2024",
     901, "What's Up Taiwan"),
    ("President's New Year's Speech Calls To Bolster Defense – Jan. 1, 2026", 1621,
     "TaiwanPlus News"),
    ("Mass Lawmaker Recall｜TaiwanPlus News ⏰ 1800, July 21, 2025｜TaiwanPlus News",
     1621, "TaiwanPlus News"),
    ("Taiwan-China Relations, Here's What Happened ⏰ Saturday, June 7, 2025｜TaiwanPlus News",
     901, "Here's What Happened"),

    # --- branded shows win over the length rule -----------------------------
    # Both sit exactly on a bulletin runtime. If SHOW_PROGRAMS ever stops being
    # checked first, these two flip and ~300 rows silently become bulletins.
    ("How Information Manipulation Thrives on TikTok | Zoom In Zoom Out", 901,
     "Zoom In Zoom Out"),
    ("Medical Diplomacy in Geneva Despite WHA Exclusion｜Zoom In Zoom Out", 894,
     "Zoom In Zoom Out"),
    ("The Week in Washington | DC Insiders", 1621, "DC Insiders"),
    ("Has Taiwan Been Helping Russia's War In Ukraine? | Correspondents", 838,
     "Correspondents"),
    ("Can Tea in Taiwan Survive Global Warming? | Finding Formosa", 841,
     "Finding Formosa"),
    # Long episode sits above NEWSCAST_LONG_MIN; the short cut-down below it.
    ("Inside Taiwan’s Underground Idol Culture: Fans, Fame and Dreams | Generation Why",
     1732, "Generation Why"),
    ("How To Deal With Haters Like a Pro | Generation Why", 100, "Generation Why"),
    ("Living with Dignity: How Young Taiwanese Fight for Control Over Their Lives | Taiwan Unfiltered",
     1606, "Taiwan Unfiltered"),

    # --- ordinary clips -----------------------------------------------------
    ("Body of American Man Swept Out to Sea Recovered｜TaiwanPlus News", 95,
     C.DEFAULT_PROGRAM),
    ("DPP Nominates Three Candidates for 2026 Mayoral Races｜TaiwanPlus News", 120,
     C.DEFAULT_PROGRAM),
    ("Hualien Tourism Subsidies Kick Off June 1｜TaiwanPlus News", 88,
     C.DEFAULT_PROGRAM),
]

# Real `Finding Formosa` episodes from 2026-07 onwards, after the titles stopped
# carrying the show name. They are on the `Taiwan Explained by TaiwanPlus`
# channel and they are long, so both a channel rule and a length rule would
# "fix" them — and both would be wrong, because that same channel also carries
# `University Open House...` (122s), a genuine news clip, and 9 more like it.
# These belong in the override table. Pinned here so the default stays honest.
UNATTRIBUTABLE = [
    ("Why Are Taiwan's Coasts Disappearing Faster Than Anywhere Else?", 795),
    ("Has Nuclear Waste Poisoned This Entire Island?", 2268),
    ("Why Nuclear Power in Taiwan Is Such a Controversial Issue?", 2350),
    ("University Open House, Airsoft Competition Boost Military Awareness", 122),
]


# Shorts are always 新聞短片, show suffix or not — the workbook labels all 599
# Shorts that way. Real Explained cut-downs.
SHORTS = [
    ("How To Deal With Haters Like a Pro | Generation Why", 100),
    ("Flexibility vs. Financial Pressure | Taiwan Unfiltered", 60),
    ("Body of American Man Swept Out to Sea Recovered｜TaiwanPlus News", 55),
]


def test_shorts_are_plain_clips():
    wrong = [t for t, n in SHORTS
             if derive_program_full(t, n, is_short=True) != C.DEFAULT_PROGRAM]
    assert not wrong, "Shorts given a show program:\n  " + "\n  ".join(wrong)


def test_cases():
    wrong = [f"{t[:60]!r} ({n}s) -> {derive_program_full(t, n)!r}, want {want!r}"
             for t, n, want in CASES if derive_program_full(t, n) != want]
    assert not wrong, "misattributed:\n  " + "\n  ".join(wrong)


def test_no_channel_guessing():
    """Titles with nothing to go on stay on the default — they are not guessed."""
    wrong = [t for t, n in UNATTRIBUTABLE
             if derive_program_full(t, n) != C.DEFAULT_PROGRAM]
    assert not wrong, ("these are being guessed rather than left for the override "
                       "table:\n  " + "\n  ".join(wrong))


def test_missing_input_does_not_raise():
    """A broken row must land on the default, not crash the monthly run."""
    for title in ("", None, "｜TaiwanPlus News"):
        assert derive_program_full(title, 901) == C.DEFAULT_PROGRAM
    # A bulletin with no runtime still has to land on a bulletin program.
    assert derive_program_full("Swine Fever Scare in Kinmen Islands – July 17, 2026",
                               None) in C.NEWSCAST_PROGRAMS


def test_workbook_regression():
    """
    Full-corpus check against the hand-filled column, when the workbook is here.

    Skipped rather than failed in the container, which has no workbook — the
    point is to catch a rule change that costs accuracy, not to make the image
    build depend on a 27 MB spreadsheet.
    """
    import pandas as pd

    if not C.WORKBOOK.exists():
        # Under pytest, report a real skip. Standalone (which is how the image
        # build runs it, with no workbook present), just say so and pass —
        # raising pytest's Skipped here would escape the __main__ runner and
        # fail the build for the one environment that legitimately cannot run
        # this check.
        if "pytest" in sys.modules:
            import pytest
            pytest.skip(f"workbook not present ({C.WORKBOOK.name})")
        print(f"      SKIP (no {C.WORKBOOK.name})")
        return

    from pipeline.program import add_program

    df = pd.read_excel(C.WORKBOOK, sheet_name="video_report_TaiwanPlusNews_V_v",
                       usecols=["video_id", "video_title", "video_length", "type",
                                "program"])
    # Same Shorts membership the pipeline uses: `type`, or the `shorts` sheet
    # (which `type` lags behind).
    from pipeline.enrich import load_shorts_ids
    ids = load_shorts_ids(C.WORKBOOK)
    df["is_short"] = (df["type"] == "Shorts") | df["video_id"].astype(str).str.strip().isin(ids)
    # The workbook has one `Dc Insiders`; the regex normalises casing, which is
    # the column being wrong rather than the rule.
    truth = df["program"].replace({"Dc Insiders": "DC Insiders"})
    acc = (add_program(df, short_col="is_short") == truth).mean()
    assert acc >= 0.99, f"program attribution fell to {acc:.4f} (was 0.9951)"
    print(f"      workbook: {acc:.4f} over {len(df)} rows")


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}\n      {exc}")
    raise SystemExit(failures)
