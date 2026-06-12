"""
Generate SYNTHETIC sample data with `faker` for the public GitHub repo.

The real TaiwanPlus dataset is proprietary and is git-ignored. This script
produces a fake-but-schema-faithful CSV so the README's "How to run" works and
reviewers can see the expected input format — without exposing any real titles,
tags, or internal metrics.

Output: data/sample_news.csv  (same schema as data/splits/*.csv)
    video_id, time_published, video_title, Tag, ContentCategoryName, target_category

Headlines are composed from per-class templates filled with faker fake entities
(fake people / companies / cities). Public geopolitical entities (US, China,
Taiwan) are used for realism — they are not proprietary. The "｜TaiwanPlus News"
suffix and JSON-style Tag formatting mirror the real data so the preprocessing
(clean_title / clean_tag) is exercised.

Usage:
    python scripts/generate_sample_data.py            # 90 rows (10 per class)
    python scripts/generate_sample_data.py --per-class 20 --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from faker import Faker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "data" / "sample_news.csv"

fake = Faker()

# class -> (plausible source ContentCategoryName options, headline templates).
# Templates are lambdas so faker is re-rolled per row.
SCHEMA = {
    "International Relations": (
        ["Diplomacy", "Asia-Pacific", "Europe", "World News"],
        [
            lambda: f"{fake.country()} and {fake.country()} Sign New Trade Pact",
            lambda: f"Taiwan Opens Representative Office in {fake.city()}",
            lambda: f"UN Summit Addresses Crisis in {fake.country()}",
            lambda: f"Former President Visits {fake.country()} to Boost Ties",
        ],
    ),
    "US Relations": (
        ["Americas", "Taiwan-US Relations", "DC Insiders"],
        [
            lambda: f"US Senate Passes Bill on {fake.word().title()} Policy",
            lambda: f"Washington Announces New Sanctions on {fake.country()}",
            lambda: f"{fake.name()} Confirmed as US Trade Representative",
            lambda: f"US Approves Defense Support Package for Allies",
        ],
    ),
    "China Relations": (
        ["China", "Hong Kong", "Taiwan-China Relations"],
        [
            lambda: f"Beijing Responds to Tensions in the Taiwan Strait",
            lambda: f"China and {fake.country()} Strengthen Economic Ties",
            lambda: f"Cross-Strait Talks Resume After {fake.random_int(2, 9)} Months",
            lambda: f"Hong Kong Court Rules on {fake.word().title()} Case",
        ],
    ),
    "Military": (
        ["Military"],
        [
            lambda: f"Taiwan Tests New {fake.word().title()} Defense System",
            lambda: f"Pentagon Approves Arms Sale Worth US${fake.random_int(100, 900)}M",
            lambda: f"Joint Military Exercises Held off {fake.city()} Coast",
            lambda: f"Navy Commissions New {fake.word().title()}-Class Frigate",
        ],
    ),
    "Politics": (
        ["Politics"],
        [
            lambda: f"{fake.name()} Wins Legislative Seat in {fake.city()}",
            lambda: f"Cabinet Reshuffle Announced Ahead of Budget Vote",
            lambda: f"Parliament Debates {fake.word().title()} Reform Bill",
            lambda: f"Ruling Party Picks {fake.name()} as Election Candidate",
        ],
    ),
    "Social and Rights": (
        ["Labor Affairs", "Human Rights", "Education", "Crime", "Health"],
        [
            lambda: f"Labor Union Stages Protest in {fake.city()}",
            lambda: f"Court Rules on {fake.word().title()} Rights Case",
            lambda: f"New Policy Expands Healthcare Access in {fake.city()}",
            lambda: f"Education Ministry Reforms {fake.word().title()} Curriculum",
        ],
    ),
    "Tech and Business": (
        ["Economy", "Business", "Technology and Science"],
        [
            lambda: f"{fake.company()} Reports Record Quarterly Earnings",
            lambda: f"Chipmaker {fake.company()} Expands {fake.city()} Plant",
            lambda: f"Central Bank Holds Interest Rates Amid Inflation Worries",
            lambda: f"{fake.company()} Unveils New AI Chip at Tech Expo",
        ],
    ),
    "Environment and Climate": (
        ["Climate and Natural Disasters", "Environment", "Powering Taiwan", "Animals"],
        [
            lambda: f"Typhoon {fake.first_name()} Brings Floods to {fake.city()}",
            lambda: f"{fake.city()} Launches Offshore Wind Energy Project",
            lambda: f"Record Heat Wave Hits {fake.country()} This Summer",
            lambda: f"Conservationists Work to Protect {fake.word().title()} Habitat",
        ],
    ),
    "Culture and Lifestyle": (
        ["Arts and Entertainment", "Travel and Food", "Taiwan Culture", "Sports"],
        [
            lambda: f"{fake.city()} Film Festival Opens with Star-Studded Premiere",
            lambda: f"Night Market in {fake.city()} Wins Tourism Award",
            lambda: f"{fake.name()} Wins Gold at International Championship",
            lambda: f"Indigenous Festival Celebrates {fake.word().title()} Traditions",
        ],
    ),
}

TAG_POOL = ["Taiwan", "Asia", "Policy", "Economy", "Diplomacy", "Defense", "Trade",
            "Election", "Climate", "Technology", "Culture", "Cross-Strait", "Beijing",
            "Washington", "Energy", "Health", "Sports", "Society"]


def make_tag() -> str:
    """Mirror the real Tag format: a JSON-ish list string with quotes/brackets."""
    tags = random.sample(TAG_POOL, k=random.randint(2, 4))
    return json.dumps(tags)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--per-class", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    Faker.seed(args.seed)
    random.seed(args.seed)

    rows = []
    for cls, (sources, templates) in SCHEMA.items():
        for _ in range(args.per_class):
            title = random.choice(templates)()
            rows.append({
                "video_id": fake.bothify("vid_########"),
                "time_published": fake.date_time_between(
                    start_date="-2y", end_date="now").strftime("%Y-%m-%d %H:%M:%S"),
                "video_title": f"{title}｜TaiwanPlus News",
                "Tag": make_tag(),
                "ContentCategoryName": random.choice(sources),
                "target_category": cls,
            })

    random.shuffle(rows)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} synthetic rows -> {args.out}")
    print(df["target_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
