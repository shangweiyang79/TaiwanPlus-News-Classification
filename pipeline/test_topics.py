"""
Tests for the related-topics step that need no BigQuery and no API key.

    python -m pipeline.test_topics
"""

from __future__ import annotations

import datetime as dt

from pipeline import config as C, run_month, topics
import gemini_topics as G


def test_clean_topics():
    assert G.clean_topics(["Military", "Military", "Nope", "Politics"]) == ["Military", "Politics"]
    assert G.clean_topics(G.CLASSES[:5]) == G.CLASSES[:3]       # capped, order kept
    assert G.clean_topics("Military") == [] and G.clean_topics(None) == []


def test_text_has_no_boilerplate():
    text = G.build_text("Harbor Opens｜TaiwanPlus News", ["Port", "TaiwanPlus News"],
                        "A new harbor opened. https://x.test/a\n📹 Reporter(s): Someone\n#Port")
    assert "A new harbor opened." in text and "Port" in text
    assert "Someone" not in text and "http" not in text and "TaiwanPlus News" not in text
    # no metadata: title only, never "nan" / "None"
    bare = G.build_text("Harbor Opens", None, float("nan"))
    assert bare == "TITLE: Harbor Opens", bare


def test_failed_rows_are_not_written():
    out = topics.to_output_frame(["a", " b "], [[], ["Military", "Politics"]],
                                 ["ERROR: x", "why"], "v1", dt.date(2026, 1, 1))
    assert out["video_id"].tolist() == ["b"]
    assert out["topics"].tolist() == [["Military", "Politics"]]
    assert list(out.columns) == [n for n, _, _ in topics.BQ_SCHEMA]


def test_staging_keeps_repeated():
    modes = {f.name: f.mode for f in topics._schema(staging=True)}
    assert modes["topics"] == "REPEATED" and modes["video_id"] == "NULLABLE"


def _month(argv, topics_run):
    """run_month.main with every other stage stubbed; returns (exit code, call order)."""
    calls = []
    saved = (run_month.run_one, run_month.bq_inputs.assert_fresh,
             run_month.bq_inputs.fetch_shorts_ids, run_month.topics.run, C.GCP_PROJECT)
    run_month.run_one = lambda month, *a, **k: calls.append(month)
    run_month.bq_inputs.assert_fresh = lambda *a, **k: None
    run_month.bq_inputs.fetch_shorts_ids = lambda **k: set()

    def fake(**k):
        calls.append(("topics", k["dry_run"]))
        return topics_run()
    run_month.topics.run = fake
    C.GCP_PROJECT = C.GCP_PROJECT or "test"
    try:
        return run_month.main(["--month", "2026-11", "--from-bq", *argv]), calls
    finally:
        (run_month.run_one, run_month.bq_inputs.assert_fresh,
         run_month.bq_inputs.fetch_shorts_ids, run_month.topics.run, C.GCP_PROJECT) = saved


def test_runs_once_after_all_months():
    assert _month(["--catch-up", "1"], lambda: 0) == (0, ["2026-10", "2026-11", ("topics", False)])
    assert _month(["--dry-run"], lambda: 0) == (0, ["2026-11", ("topics", True)])


def test_can_be_skipped():
    for flag in ("--no-topics", "--no-gemini"):
        assert _month([flag], lambda: 0) == (0, ["2026-11"]), flag


def test_topics_only():
    assert _month(["--topics-only"], lambda: 0) == (0, [("topics", False)])


def test_failure_fails_the_job_after_labels_are_written():
    def boom():
        raise RuntimeError("no quota")
    assert _month([], boom) == (1, ["2026-11", ("topics", False)])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
