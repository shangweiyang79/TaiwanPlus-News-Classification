"""
Tests for `--from-bq` (bq_inputs.py) that need no BigQuery.

The point of this path is that nothing downstream of extract can tell it apart
from the CSV it replaces, and that a stale weekly pull stops the run instead of
quietly routing new Shorts through the horizontal cascade.

    python -m pytest pipeline/test_bq_inputs.py -q
    python -m pipeline.test_bq_inputs            # no pytest needed
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from pipeline import bq_inputs
from pipeline.enrich import load_shorts_ids
from build_shorts_dataset import strip_boilerplate  # noqa: E402 — path set in config


def _exits(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except SystemExit:
        return True
    return False


def test_export_frame_matches_csv_shape():
    # BigQuery hands REPEATED columns back as numpy arrays
    rows = pd.DataFrame({
        "video_id": ["a" * 11, "b" * 11],
        "title": ["Title A｜TaiwanPlus News", ""],
        "tags": [np.array(["Taiwan", "TaiwanPlus News", "Cross-Strait Relations"]), np.array([])],
        "description": ["Body #KMT", None],
    })
    out = bq_inputs.to_export_frame(rows)
    assert list(out.columns) == ["yt_title", "yt_tags", "yt_description"], list(out.columns)
    assert out.index.name == "video_id"
    # `標籤` was ", ".join(tags): enrich splits on commas, multi-word tags must survive
    assert out.loc["a" * 11, "yt_tags"] == "Taiwan, TaiwanPlus News, Cross-Strait Relations"
    assert strip_boilerplate(out.loc["a" * 11, "yt_tags"]) == "Taiwan, Cross-Strait Relations"
    # empty CSV cells read back as NaN; the BQ path must look the same
    assert pd.isna(out.loc["b" * 11, "yt_tags"])
    assert pd.isna(out.loc["b" * 11, "yt_title"])
    assert pd.isna(out.loc["b" * 11, "yt_description"])
    # ...and as NaN, not pd.NA: strip_boilerplate does `if not tags`, which raises on pd.NA
    assert out.loc["b" * 11, "yt_tags"] is not pd.NA
    assert strip_boilerplate(out.loc["b" * 11, "yt_tags"]) == ""


def test_required_pull_is_after_month_close():
    need = bq_inputs.required_pull_after("2026-11")
    assert need == datetime(2026, 12, 4, tzinfo=timezone.utc), need
    # December rolls over the year
    assert bq_inputs.required_pull_after("2026-12") == datetime(2027, 1, 4, tzinfo=timezone.utc)


def test_assert_fresh():
    # the 4th-of-month pull at 10:00 Taipei = 02:00 UTC passes
    ok = datetime(2026, 12, 4, 2, 0, tzinfo=timezone.utc)
    assert not _exits(bq_inputs.assert_fresh, "2026-11", last_seen=ok)
    # Monday 12-01 09:00 Taipei does not: the last days of November may not be typed yet
    stale = datetime(2026, 12, 1, 1, 0, tzinfo=timezone.utc)
    assert _exits(bq_inputs.assert_fresh, "2026-11", last_seen=stale)


def test_check_coverage():
    df = pd.DataFrame({"video_id": [f"v{i:010d}" for i in range(100)]})
    yt_96 = pd.DataFrame(index=pd.Index(df["video_id"][:96], name="video_id"))
    yt_90 = pd.DataFrame(index=pd.Index(df["video_id"][:90], name="video_id"))
    assert not _exits(bq_inputs.check_coverage, df, yt_96)
    assert _exits(bq_inputs.check_coverage, df, yt_90)


def test_catch_up_months():
    from pipeline.run_month import previous_months
    assert previous_months("2026-12", 1) == ["2026-11"]
    assert previous_months("2026-01", 2) == ["2025-11", "2025-12"]  # oldest first, over the year
    assert previous_months("2026-07", 0) == []


def test_catch_up_flag_combinations():
    from pipeline.run_month import main
    # --only-missing never touches the rows --overwrite exists to relabel
    assert _exits(main, ["--month", "2026-10", "--from-bq", "--only-missing", "--overwrite"])
    # catch-up months have no per-month CSV inputs, so it is BigQuery only
    assert _exits(main, ["--month", "2026-10", "--input-prefix", "gs://x/inputs", "--catch-up", "1"])


def test_extra_ids_are_unioned():
    ids = load_shorts_ids(None, None, {"apiShort001", "wbShort0001"})
    assert ids == {"apiShort001", "wbShort0001"}, ids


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
