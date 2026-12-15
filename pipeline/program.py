"""
Full program attribution — the branded shows AND the three news bulletins.

`enrich.derive_program` answers the classifier's question: which of the 9 branded
shows is this, if any. It never has to name a bulletin, because bulletins are
dropped before it runs. Performance analysis asks a different question — the
bulletins are the channel's largest shows and `What's Up Taiwan` has to be
separable from `TaiwanPlus News` — so this module adds the layer that splits
them, without touching the filter the classifier depends on.

Measured against the workbook's hand-filled `program` column, all 15,745 rows:

    overall  0.9951      2024 0.9956   2025 0.9953   2026 0.9944
    bulletins told apart: 3,083 rows, 20 wrong

The residual is titles carrying no signal at all (`others`, `Exclusive`,
`Special Report`) plus, since 2026-07, `Finding Formosa` episodes that stopped
suffixing their titles. None of these is fixable by a rule — see
`build_program_dim` for the override table that handles them by hand.
"""

from __future__ import annotations

import pandas as pd

from . import config as C
from .enrich import derive_program, is_newscast


def derive_program_full(title, video_length, is_short: bool = False) -> str:
    """
    Program name from the title, splitting the bulletins by runtime.

    A Short is always the plain-clip default, whatever its title says. Editors
    label every Short `新聞短片` in the workbook (599/599), including the
    cut-downs that carry a show suffix (`... | Generation Why`, `... | Taiwan
    Unfiltered`): the show is the long episode, the Short is a clip of it.
    Whether a row is a Short cannot come from the title or the length — see
    `enrich.load_shorts_ids` — so the caller has to say.

    Otherwise order matters and is the whole correctness argument: the branded
    shows are claimed first, so `Zoom In Zoom Out` (median 901s) and `DC
    Insiders` (1621s) can never be captured by the bulletin length rule that
    follows them.

    Deliberately takes no channel argument — see the NOTE in config.py.
    """
    if is_short is True:
        return C.DEFAULT_PROGRAM
    program = derive_program(title)
    if program != C.DEFAULT_PROGRAM:
        return program

    text = "" if pd.isna(title) else str(title)
    if is_newscast(text):
        if C.NEWSCAST_HWH_RE.search(text):
            return "Here's What Happened"
        length = pd.to_numeric(video_length, errors="coerce")
        if pd.notna(length) and length >= C.NEWSCAST_LONG_MIN:
            return "TaiwanPlus News"
        return "What's Up Taiwan"

    return program


def add_program(df: pd.DataFrame, *, title_col: str = "video_title",
                length_col: str = "video_length",
                short_col: str | None = None) -> pd.Series:
    """Vectorised `derive_program_full` over a frame. `short_col` is a bool column."""
    shorts = (df[short_col].fillna(False).astype(bool) if short_col
              else pd.Series(False, index=df.index))
    return pd.Series(
        [derive_program_full(t, n, bool(s))
         for t, n, s in zip(df[title_col], df[length_col], shorts)],
        index=df.index, dtype="object")


def unattributed(df: pd.DataFrame, *, program_col: str = "program",
                 channel_col: str = "channel_display_name") -> pd.DataFrame:
    """
    Rows that fell to the default on a channel where that is implausible.

    Every video on `TaiwanPlus Livestream` or `Taiwan Explained by TaiwanPlus`
    belongs to *some* show, so one landing on `新聞短片` means the title stopped
    carrying its program name. That is exactly what happened to `Finding
    Formosa` from 2026-07-23 on, and it is invisible in the output — the rows
    are simply absorbed into the largest bucket.

    Surfacing them is the whole mechanism: an operator reads the list and
    records a decision in the override table — including "this really is a plain
    clip", so a settled row stops being asked about. A month that suddenly
    contributes many of these means a title convention changed again.
    """
    return df[(df[channel_col] != C.NEWS_CHANNEL)
              & (df[program_col] == C.DEFAULT_PROGRAM)]
