"""
Build the blind gold sheet for multi-topic labelling (see gemini_topics.py).

    python scripts/build_topics_review.py      # -> data/topics/topics_review.xlsx

60 videos of the current year: 16 drawn at random from everything, then 44 from
stories that touch two or more easily-confused topics (keyword strata). The random
part is what estimates real-world quality; the strata are where errors live. One
third is the dev half (prompt tuning), two thirds the test half (the go/no-go score).

It was 150; the reviewer asked for fewer. The other 90 are kept, unlabelled, in
topics_review_reserve.csv: with ~40 scored videos the result carries roughly +/-8
points, so a score close to the gate needs more labels, not a judgement call.

No model answer appears in the sheet, and neither does `new_category` or the
stratum: showing any of them would anchor the labels they are meant to check.
Those, plus the dev/test split, go to topics_review_key.csv — do not open it before
labelling is finished.

    python scripts/build_topics_review.py --round 2   # -> topics_review_2.xlsx

Round 1 failed the gate and its answers have been read, so all of it is now dev data.
Round 2 is 40 fresh videos from the reserve, all test, labelled under the rules
settled after round 1 (they are written on the sheet's first tab).

Refuses to overwrite an existing sheet: it holds hand labels that exist nowhere else.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")]

from gemini_topics import (  # noqa: E402
    description_body, fetch_rows, title_only, topic_tags)

OUT_DIR = PROJECT_ROOT / "data" / "topics"
SHEET = OUT_DIR / "topics_review.xlsx"
KEY = OUT_DIR / "topics_review_key.csv"
RESERVE = OUT_DIR / "topics_review_reserve.csv"
SHEET_2 = OUT_DIR / "topics_review_2.xlsx"
KEY_2 = OUT_DIR / "topics_review_key_2.csv"
N_ROUND_2 = 40
SEED = 20261224
N_RANDOM = (16, 24)        # (in the sheet, in reserve)

# column header -> (internal class, scope shown to the reviewer)
TOPIC_COLUMNS = {
    "國際關係": ("International Relations", "美、中以外的國家與國際組織：戰爭、區域政治、台灣與日本／歐洲／友邦的外交；台灣企業到海外投資設廠不算"),
    "科技商業": ("Tech and Business", "所有經濟內容：企業、半導體、AI、股市、總經、貿易與關稅"),
    "文化生活": ("Culture and Lifestyle", "藝文、娛樂、旅遊、美食、體育、節慶、原住民與台灣文化、教育（學校、學生）"),
    "中國關係": ("China Relations", "中國、香港、兩岸；含中國軍機艦／海警在台灣周邊的活動、中國對台施壓；美國或其他國家談論、應對中國也算"),
    "軍事": ("Military", "軍隊、武器、軍售、國防預算、演習、軍機艦動態、國防戰略，主角是這些就一律算；海巡／海警的巡邏、對峙、驅離不算"),
    "社會人權": ("Social and Rights", "勞工、人權、犯罪司法、公衛、LGBTQ、原住民權益、移民"),
    "台灣政治": ("Politics", "台灣國內政治：選舉、立法院、政黨、政府人事；間諜、滲透、統戰等國安案件也算"),
    "環境氣候": ("Environment and Climate", "氣候、天災、天氣、環保政策、野生動物、能源政策"),
    "美國關係": ("US Relations", "美國政府或美國政治是行動者、美國對台／對中／對外政策、台美關係；對其他國家的行動也算，和台灣無關也一樣"),
}

KEYWORDS = {
    "cn": r"\b(china|chinese|beijing|pla|xi jinping|cross-strait|hong kong)\b",
    "us": r"\b(trump|pentagon|washington|u\.s\.|united states|american?|white house|rubio|congress)\b",
    "mil": r"\b(military|defen[sc]e|weapons?|arms|missiles?|drones?|warplanes?|warships?|navy|naval|troops|army|submarines?|drills?|coast guard)\b",
    "biz": r"\b(tariffs?|trade|exports?|tsmc|chips?|semiconductors?|econom\w+|investments?|compan(?:y|ies)|markets?|ai)\b",
    "pol": r"\b(legislat\w+|lawmakers?|kmt|dpp|tpp|elections?|opposition|recall|mayor\w*|premier|cabinet)\b",
    "soc": r"\b(rights|court|police|workers?|labor|students?|schools?|health|migrants?|arrested|sentenced|lgbtq?|indigenous)\b",
    "env": r"\b(climate|typhoon|earthquake|energy|nuclear|emissions?|solar|wind power|wildlife|flood\w*)\b",
}
# (name, (in the sheet, in reserve), test on the flags). First match wins, so order matters.
STRATA = [
    ("cn+us+mil", (6, 9), lambda f: f["cn"] and f["us"] and f["mil"]),
    ("us+biz", (8, 12), lambda f: f["us"] and f["biz"]),
    ("pol+mil/cn/us", (6, 9), lambda f: f["pol"] and (f["mil"] or f["cn"] or f["us"])),
    ("cn+mil", (8, 12), lambda f: f["cn"] and f["mil"]),
    ("us+mil", (6, 9), lambda f: f["us"] and f["mil"]),
    ("cn+us", (4, 6), lambda f: f["cn"] and f["us"]),
    ("other pair", (6, 9), lambda f: sum(f.values()) >= 2),
]


def flags(text: str) -> dict[str, bool]:
    out = {k: bool(re.search(p, text, re.I)) for k, p in KEYWORDS.items()}
    out["us"] = out["us"] or bool(re.search(r"\bUS\b", text))  # case matters: not "us"
    return out


def stratum(text: str) -> str:
    f = flags(text)
    return next((name for name, _, test in STRATA if test(f)), "single")


def drop_near_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """One per recurring headline (`China Sends 23 Warplanes...`), numbers ignored."""
    key = (df["title_clean"].str.lower().str.replace(r"[^a-z ]+", " ", regex=True)
           .str.split().map(lambda w: " ".join(w[:5])))
    return df[~key.duplicated()]


def pick(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows for the sheet, reserve rows)."""
    pool = drop_near_duplicates(df.sample(frac=1, random_state=SEED))
    n_rand = sum(N_RANDOM)
    groups = [(pool.head(n_rand).assign(sample="random"), N_RANDOM)]
    rest = pool.iloc[n_rand:]
    groups += [(rest[rest["stratum"] == name].head(sum(n)).assign(sample="strata"), n)
               for name, n, _ in STRATA]
    for g, n in groups:
        if len(g) < sum(n):
            print(f"  note: only {len(g)} of {sum(n)} rows for {g['stratum'].iloc[:1].tolist()}")
    out = pd.concat([g.head(n[0]) for g, n in groups])
    # Every third row within each (sample, stratum) order, so both parts have the same mix.
    out = out.sort_values(["sample", "stratum"], kind="stable")
    out["half"] = ["dev" if i % 3 == 0 else "test" for i in range(len(out))]
    reserve = pd.concat([g.iloc[n[0]:] for g, n in groups])
    return out.sample(frac=1, random_state=SEED + 1).reset_index(drop=True), reserve


def write_sheet(df: pd.DataFrame, path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter as L
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    info = wb.active
    info.title = "說明"
    lines = [
        ("怎麼標", True),
        ("在「標註」分頁，每支影片把符合的主題選「V」，至少 1 個、最多 3 個。其他欄位不用改。", False),
        ("可以分批標，存檔就好。沒標的列會自動略過。", False),
        ("", False),
        ("判斷標準：明顯談到就算（比第一輪寬）", True),
        ("問自己：這則新聞有沒有真的在講這個主題？有就標，不必是最主要的那一個。", False),
        ("要標：發生了什麼事、誰做的、對誰做的、這則新聞為什麼重要。", False),
        ("不標：背景一句帶過（amid tensions with China）、結尾順帶的回應、只是人物國籍或地點、只出現在 tag。", False),
        ("", False),
        ("例子（虛構）", True),
        ("美國批准對台出售火箭系統 → 美國關係 + 軍事", False),
        ("同一則，最後一句「北京譴責」→ 仍是 美國關係 + 軍事", False),
        ("九架中國軍機越過海峽中線 → 中國關係 + 軍事", False),
        ("海巡驅離中國海警船 → 只有 中國關係（海巡／海警本身不算軍事）", False),
        ("在野黨擋下潛艦預算 → 台灣政治 + 軍事", False),
        ("美國驅逐艦通過台灣海峽 → 美國關係 + 軍事", False),
        ("美國財政部長稱與北京關係穩定 → 美國關係 + 中國關係", False),
        ("里長收中國資金影響選舉被判刑 → 中國關係 + 台灣政治", False),
        ("晶片廠營收創新高，儘管有關稅疑慮 → 只有 科技商業", False),
        ("", False),
        ("看標題和描述判斷不了，再點連結看影片。還是無法決定，就在「不確定」選 V，並照你最傾向的答案標。", False),
        ("", False),
        ("主題範圍", True),
    ] + [(f"{h}（{c}）：{d}", False) for h, (c, d) in TOPIC_COLUMNS.items()]
    for i, (text, bold) in enumerate(lines, 1):
        cell = info.cell(i, 1, text)
        cell.font = Font(bold=bold, size=12)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    info.column_dimensions["A"].width = 110

    ws = wb.create_sheet("標註")
    topics = list(TOPIC_COLUMNS)
    head = ["#", "標題", "描述", "tag"] + topics + ["已選", "不確定", "備註", "影片連結", "video_id"]
    ws.append(head)
    first, last = 5, 4 + len(topics)          # topic columns, 1-based
    for i, r in enumerate(df.itertuples(), 1):
        row = i + 1
        ws.append([i, r.title_clean, r.body, r.tag_text] + [None] * len(topics)
                  + [f"=COUNTA({L(first)}{row}:{L(last)}{row})", None, None,
                     f"https://www.youtube.com/watch?v={r.video_id}", r.video_id])
        # ~62 characters of description per line at this width, 15pt a line.
        ws.row_dimensions[row].height = 15 * max(3, len(r.body) // 62 + 1, len(r.title_clean) // 36 + 1)
        link = ws.cell(row, last + 4)
        link.hyperlink, link.font = link.value, Font(color="0563C1", underline="single")
        for col in (2, 3, 4, last + 3, last + 5):
            c = ws.cell(row, col)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(c.value, str):       # ids/titles starting with - or = are text
                c.data_type = "s"
                c.number_format = "@"
        for col in [1, last + 1, last + 2, *range(first, last + 1)]:
            ws.cell(row, col).alignment = Alignment(horizontal="center", vertical="top")
    end = len(df) + 1
    for col in range(1, len(head) + 1):
        c = ws.cell(1, col)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    widths = [5, 42, 70, 30] + [9] * len(topics) + [7, 9, 24, 24, 15]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[L(i)].width = w
    dv = DataValidation(type="list", formula1='"V"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{L(first)}2:{L(last)}{end}")
    dv.add(f"{L(last + 2)}2:{L(last + 2)}{end}")
    n = f"${L(last + 1)}2"
    ws.conditional_formatting.add(f"{L(last + 1)}2:{L(last + 1)}{end}", FormulaRule(
        formula=[f"{n}>3"], fill=PatternFill("solid", bgColor="FFC7CE")))
    ws.conditional_formatting.add(f"A2:B{end}", FormulaRule(
        formula=[f"AND({n}>=1,{n}<=3)"], fill=PatternFill("solid", bgColor="E2EFDA")))
    ws.freeze_panes = "C2"
    wb.save(path)


def pick_round_2(df: pd.DataFrame) -> pd.DataFrame:
    """N_ROUND_2 reserve rows, same random/strata mix as the reserve; no bulletins."""
    from pipeline.enrich import is_newscast

    reserve = pd.read_csv(RESERVE, encoding="utf-8-sig")
    pool = reserve.merge(df.drop(columns="stratum"), on="video_id", how="inner")
    pool = pool[~pool["title"].map(is_newscast)].sample(frac=1, random_state=SEED + 2)
    pool = pool.sort_values(["sample", "stratum"], kind="stable").reset_index(drop=True)
    # Evenly spaced picks over the sorted pool = proportional to every stratum.
    out = pool.iloc[[int((i + 0.5) * len(pool) / N_ROUND_2) for i in range(N_ROUND_2)]]
    seen = set(pd.read_csv(KEY, encoding="utf-8-sig")["video_id"])
    assert out["video_id"].is_unique and not seen & set(out["video_id"])
    print(f"reserve: {len(reserve)} rows, {len(pool)} still usable")
    return out.assign(half="test").sample(frac=1, random_state=SEED + 3).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true",
                    help="replace an existing sheet (any labels in it are lost)")
    ap.add_argument("--round", type=int, choices=(1, 2), default=1)
    args = ap.parse_args()
    sheet, key = (SHEET, KEY) if args.round == 1 else (SHEET_2, KEY_2)
    if sheet.exists() and not args.force:
        sys.exit(f"ERROR: {sheet} already exists and may hold labels. Use --force to replace it.")

    from google.cloud import bigquery
    from pipeline import config as C
    C.require_project()
    df = fetch_rows(bigquery.Client(project=C.GCP_PROJECT))
    df["title_clean"] = df["title"].map(title_only)
    df["body"] = df["description"].map(description_body)
    df["tag_text"] = [topic_tags(t, d) for t, d in zip(df["tags"], df["description"])]
    print(f"{len(df)} classified videos; {int((df['body'] == '').sum())} without a description")
    df = df[(df["title_clean"].str.len() >= 6) & (df["body"] != "")].copy()
    df["stratum"] = [stratum(f"{t} {b}") for t, b in zip(df["title_clean"], df["body"])]
    print(df["stratum"].value_counts().to_string())

    if args.round == 2:
        out, reserve = pick_round_2(df), None
    else:
        out, reserve = pick(df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_sheet(out, sheet)
    out[["video_id", "sample", "stratum", "half", "new_category", "source"]].to_csv(
        key, index=False, encoding="utf-8-sig")
    if reserve is not None:
        reserve[["video_id", "sample", "stratum"]].to_csv(
            RESERVE, index=False, encoding="utf-8-sig")
    print(f"\nSaved {sheet} ({len(out)} rows)")
    print(out.groupby(["sample", "half"]).size().to_string())


if __name__ == "__main__":
    main()
