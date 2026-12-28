"""
Score multi-topic labelling against the hand-labelled sheet (build_topics_review.py).

    python scripts/eval_topics.py            # dev: use this while changing the prompt
    python scripts/eval_topics.py --final    # test: the go/no-go number, run ONCE

Dev is all of round 1: its test half was scored on 2026-12-28 (prompt p3, failed) and
its answers have been read since. Test is round 2 (topics_review_2.xlsx).

Every number is per (video, topic) pair:
  precision  of the topics the model gave, how many the reviewer also gave
  recall     of the topics the reviewer gave, how many the model found

Changing the prompt after seeing a --final score turns the test half into a second
dev half and the number stops meaning anything.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")]

import gemini_topics as G  # noqa: E402
from build_topics_review import KEY, KEY_2, SHEET, SHEET_2, TOPIC_COLUMNS  # noqa: E402

OUT_DIR = PROJECT_ROOT / "results" / "topics"
# Rows whose label the reviewer changed after settling a definition. Kept apart so
# the sheet still holds the original blind labels. Columns: video_id, topics
# ("A; B"), note.
ADJUDICATED = SHEET.parent / "topics_adjudicated.csv"
# Precision was 0.85 for round 1. Lowered on 2026-12-28, before round 2 was scored: the
# reviewer uses related topics as a supporting reference, not as an exact label.
MIN_PRECISION, MIN_RECALL = 0.75, 0.80


def load_gold(sheet: Path = SHEET, key: Path = KEY) -> pd.DataFrame:
    df = pd.read_excel(sheet, sheet_name="標註", dtype=str)
    boxes = df[list(TOPIC_COLUMNS)].fillna("").apply(lambda c: c.str.strip() != "")
    df["gold"] = [[TOPIC_COLUMNS[h][0] for h in TOPIC_COLUMNS if row[h]]
                  for _, row in boxes.iterrows()]
    if ADJUDICATED.exists():
        adj = pd.read_csv(ADJUDICATED, encoding="utf-8-sig").set_index("video_id")["topics"]
        adj = adj[adj.index.isin(df["video_id"])]
        named = {v: [t.strip() for t in s.split(";")] for v, s in adj.items()}
        if any(t not in G.CLASSES for ts in named.values() for t in ts):
            sys.exit(f"ERROR: unknown topic in {ADJUDICATED}")
        df["gold"] = [named.get(v, g) for v, g in zip(df["video_id"], df["gold"])]
        print(f"{len(named)} label(s) replaced by the reviewer's later rulings")
    df["unsure"] = df["不確定"].fillna("").str.strip() != ""
    n = df["gold"].str.len()
    if (n > G.MAX_TOPICS).any():
        sys.exit(f"ERROR: more than {G.MAX_TOPICS} topics on row(s) "
                 f"{df.loc[n > G.MAX_TOPICS, '#'].tolist()} — fix the sheet first.")
    print(f"labelled {int((n > 0).sum())}/{len(df)} rows; {int(df['unsure'].sum())} marked unsure")
    out = df.loc[n > 0, ["video_id", "標題", "gold", "unsure"]].rename(columns={"標題": "title"})
    return out.merge(pd.read_csv(key, encoding="utf-8-sig"), on="video_id",
                     how="left", validate="one_to_one")


def score(gold: pd.Series, pred: pd.Series) -> dict:
    tp = sum(len(set(g) & set(p)) for g, p in zip(gold, pred))
    n_pred, n_gold = sum(map(len, pred)), sum(map(len, gold))
    return {"n": len(gold),
            "precision": tp / n_pred if n_pred else 0.0,
            "recall": tp / n_gold if n_gold else 0.0,
            "exact": sum(set(g) == set(p) for g, p in zip(gold, pred)) / max(len(gold), 1),
            "off_by_1_max": sum(len(set(g) ^ set(p)) <= 1 for g, p in zip(gold, pred)) / max(len(gold), 1),
            "shares_a_topic": sum(bool(set(g) & set(p)) for g, p in zip(gold, pred)) / max(len(gold), 1),
            "topics_per_video": n_pred / max(len(gold), 1)}


def delivered(primary: str, topics: list[str]) -> list[str]:
    """What users will see: `new_category` + up to 2 related topics."""
    return [primary] + [t for t in topics if t != primary][:2]


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Two runs on identical input, so the noise floor is measured, not assumed."""
    from google.cloud import bigquery
    from gemini_classify import make_client
    from pipeline import config as C

    rows = G.fetch_rows(
        bigquery.Client(project=C.GCP_PROJECT), where="c.video_id IN UNNEST(@ids)",
        params=[bigquery.ArrayQueryParameter("ids", "STRING", df["video_id"].tolist())])
    texts = [G.build_text(t, g, d) for t, g, d in zip(rows["title"], rows["tags"], rows["description"])]
    client = make_client()
    rows["pred"], rows["why"] = G.run(texts, client)
    rows["pred2"], _ = G.run(texts, client)
    return df.merge(rows[["video_id", "pred", "why", "pred2"]], on="video_id", validate="one_to_one")


def report(df: pd.DataFrame) -> bool:
    failed = (df["pred"].str.len() == 0) | (df["pred2"].str.len() == 0)
    if failed.any():
        print(f"WARNING: {int(failed.sum())} row(s) failed and are not scored: "
              f"{df.loc[failed, 'why'].iloc[0]}")
        df = df[~failed]
    final = pd.Series([delivered(p, t) for p, t in zip(df["new_category"], df["pred"])], index=df.index)
    single = df["new_category"].map(lambda c: [c])
    rows = {
        "model topics (gate)": score(df["gold"], df["pred"]),
        "delivered: new_category + related": score(df["gold"], final),
        "today: new_category only": score(df["gold"], single),
    }
    for s in ("random", "strata"):
        m = df["sample"] == s
        if m.any():
            rows[f"model topics, {s} rows"] = score(df.loc[m, "gold"], df.loc[m, "pred"])
    sure = ~df["unsure"]
    if (~sure).any() and sure.any():
        rows["model topics, sure rows only"] = score(df.loc[sure, "gold"], df.loc[sure, "pred"])
    print("\n" + pd.DataFrame(rows).T.round(3).to_string())
    print(f"\nreviewer: {df['gold'].str.len().mean():.2f} topics per video")
    same = sum(set(a) == set(b) for a, b in zip(df["pred"], df["pred2"])) / len(df)
    print(f"same input twice -> same answer on {same:.1%} of videos")

    per = []
    for c in G.CLASSES:
        g, p = df["gold"].map(lambda x: c in x), df["pred"].map(lambda x: c in x)
        tp = int((g & p).sum())
        per.append((c, int(g.sum()), int(p.sum()), tp / p.sum() if p.sum() else None,
                    tp / g.sum() if g.sum() else None))
    print("\nper topic (few rows each — indicative only)")
    print(pd.DataFrame(per, columns=["topic", "gold", "model", "precision", "recall"]).round(2).to_string(index=False))

    r = rows["model topics (gate)"]
    ok = r["precision"] >= MIN_PRECISION and r["recall"] >= MIN_RECALL
    print(f"\n{'PASS' if ok else 'FAIL'}: precision {r['precision']:.3f} (>= {MIN_PRECISION}), "
          f"recall {r['recall']:.3f} (>= {MIN_RECALL}), n={r['n']}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--final", action="store_true", help="score the held-out test half")
    args = ap.parse_args()
    half = "test" if args.final else "dev"
    if args.final:
        import datetime as dt
        saved = dt.datetime.fromtimestamp(SHEET_2.stat().st_mtime)
        print(f"{SHEET_2.name} last saved {saved:%Y-%m-%d %H:%M}")
        if any(OUT_DIR.glob("eval_test_round2_*.csv")):
            sys.exit("ERROR: round 2 has already been scored; it can only be used once.")
        df = load_gold(SHEET_2, KEY_2)
        if len(df) < len(pd.read_csv(KEY_2)):
            sys.exit("ERROR: some rows are not labelled yet; nothing was scored.")
        half = "test_round2"
    else:
        df = load_gold()
    if df.empty:
        sys.exit("ERROR: nothing labelled yet.")
    print(f"half: {half} ({len(df)} rows)   model: {G.model_tag()}")
    out = predict(df)
    ok = report(out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"eval_{half}_{G.PROMPT_VERSION}.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved {path}")
    if not args.final:
        for r in out.itertuples():
            if set(r.gold) != set(r.pred):
                print(f"- {r.title[:90]}\n    reviewer {r.gold}\n    model    {r.pred}  ({r.why[:160]})")
    sys.exit(0 if ok or not args.final else 1)


if __name__ == "__main__":
    main()
