"""
Regression tests for the newscast filter.

This filter decides whether a video ever gets classified at all, and both of its
failure modes are silent: a wrongly-excluded clip never appears in the output
table and nobody notices it is missing, while a wrongly-included bulletin lands
a label it should not have. Every case below is a real title from the workbook
that a previous version of the rules got wrong.

    python -m pytest pipeline/test_enrich.py -q
    python pipeline/test_enrich.py            # no pytest needed
"""

from __future__ import annotations

from pipeline.enrich import is_newscast

# Full bulletins — must be EXCLUDED from classification.
NEWSCASTS = [
    "Shangri-La Dialogue, What's Up Taiwan ⏰ News at 14:00, June 1, 2025｜TaiwanPlus News",
    "Control Yuan Ethics Scanda｜TaiwanPlus News ⏰ 18:00, June 2, 2025｜TaiwanPlus News",
    "Taiwan-China Relations, Here's What Happened ⏰ Saturday, June 7, 2025｜TaiwanPlus News",
    "TaiwanPlus News – 18:00, January 4, 2024｜TaiwanPlus News",
    "Mass Lawmaker Recall｜TaiwanPlus News ⏰ 1800, July 21, 2025｜TaiwanPlus News",
    # date-only slug, no time — the form that made a length backstop look necessary
    "Swine Fever Scare in Kinmen Islands – July 17, 2026｜TaiwanPlus News",
    "TSMC Celebrates Record Q2 Earnings – July 18, 2026",
    "Reactions to TSMC's New US Investment - July 19, 2026",
    # truncated year, and the ⏰ acting as the separator
    "Cabinet Reshuffle in Wake of Recalls – Aug. 27, 20｜TaiwanPlus News",
    "China's Comment Causes Stir in India ⏰ Aug. 20, 2025｜TaiwanPlus News",
    # curly apostrophe in the show name
    "Competing With TSMC for Resources, What’s Up Taiwan –News at 10:00, Jun. 27, 2024",
    # hand-typed slugs from 2026-09 on (invented headlines, real date spellings):
    # comma missing, space missing or misplaced, doubled period, date in front
    "Minister Opens Trade Forum – Sept. 21 2026｜TaiwanPlus News",
    "Minister Opens Trade Forum – Sept.16 2026｜TaiwanPlus News",
    "Minister Opens Trade Forum – Sept .28 2026｜TaiwanPlus News",
    "Minister Opens Trade Forum – Sept .2, 2026｜TaiwanPlus News",
    "Minister Opens Trade Forum – Oct..2, 2026｜TaiwanPlus News",
    "Minister Opens Trade Forum - Dec.13, 2026 | TaiwanPlus News",
    "Aug 7, 2026 - Minister Opens Trade Forum｜TaiwanPlus News",
]

# Ordinary clips and branded shows — must be CLASSIFIED. Zoom In Zoom Out,
# Correspondents and DC Insiders all carry NewCategory in the workbook (78%,
# 92%, 100%), so excluding them as "show segments" was wrong.
CLASSIFIABLE = [
    "Body of American Man Swept Out to Sea Recovered｜TaiwanPlus News",
    "Nvidia Turns to TSMC for More H200 Chips as Chinese Demand Surges｜TaiwanPlus News",
    "How Information Manipulation Thrives on TikTok | Zoom In Zoom Out",
    "Addressing Historical Trauma With Social Work in Indigenous Communities | Zoom In Zoom Out",
    "Has Taiwan Been Helping Russia's War In Ukraine? | Correspondents",
    # 8.5-minute feature: dropped by the 400s length backstop that no longer exists
    "Exiled Hong Kong Activist Warns of China’s Transnational Repression | TaiwanPlus News",
    # dates INSIDE a headline — a story about a date, not a bulletin for one
    "Hualien Tourism Subsidies Kick Off June 1｜TaiwanPlus News",
    "World Marks Anniversary of October 7 Attacks｜TaiwanPlus News",
    "Unions Hold May 1 Labor Day Protest in Taipei｜TaiwanPlus News",
    "Taiwan Speaker Han Kuo-yu Decides Legislature To Open Feb. 20｜TaiwanPlus News",
    "Donors Cut Funding to U.N. Relief Agency in Gaza Over Oct. 7 Claims｜TaiwanPlus News",
    # month + year is not a broadcast date: "2026" must not read as day 20, year 26
    "Taiwan To Hold Local Elections in Nov. 2026｜TaiwanPlus News",
    "Local Elections Set for November 2026",
    "New Fare Rules Start on July 7｜TaiwanPlus News",
    # "Mayoral" must not read as the month May
    "DPP Nominates Three Candidates for 2026 Mayoral Races｜TaiwanPlus News",
    "Taiwan's Olympic Matches for August 4: Golf and Badminton Gold Up for Grabs",
]


def test_newscasts_excluded():
    wrong = [t for t in NEWSCASTS if not is_newscast(t)]
    assert not wrong, "these bulletins would be classified:\n  " + "\n  ".join(wrong)


def test_clips_classified():
    wrong = [t for t in CLASSIFIABLE if is_newscast(t)]
    assert not wrong, "these clips would never be classified:\n  " + "\n  ".join(wrong)


def test_missing_title_is_not_a_newscast():
    """An empty/NaN title is a broken row, not a bulletin — it must reach the
    classifier (and surface as low confidence) rather than vanish."""
    assert not is_newscast("")
    assert not is_newscast(None)
    assert not is_newscast("｜TaiwanPlus News")


def test_off_channel_shorts_only():
    """Explained contributes its Shorts; its long episodes stay out of scope."""
    import pandas as pd

    from pipeline import config as C
    from pipeline.enrich import scope_to_channels

    explained = C.SHORTS_CHANNELS[1]
    # The name BigQuery carries today (renamed from `Taiwan Explained by
    # TaiwanPlus` in 2026-10). If this fails, the extract query drops its Shorts.
    assert "TaiwanPlus Explains" in C.SHORTS_CHANNELS
    df = pd.DataFrame({
        "video_id": ["news_video", "news_short", "expl_short", "expl_video"],
        "channel_display_name": [C.NEWS_CHANNEL, C.NEWS_CHANNEL, explained, explained],
        "type": ["video", "Shorts", "Shorts", "video"],
    })
    kept = list(scope_to_channels(df)["video_id"])
    assert kept == ["news_video", "news_short", "expl_short"], kept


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
