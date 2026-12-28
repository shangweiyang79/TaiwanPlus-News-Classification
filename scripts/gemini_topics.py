"""
Multi-topic labelling: every category a story is SUBSTANTIALLY about (1-3).

`new_category` stays the single primary label. This answers a different
question — "which topics does this video belong to?" — because a story on US arms
sales to Taiwan is both US Relations and Military, and a single label has to drop
one. Used by pipeline/topics.py (production), and by eval_topics.py (gold set).

What differs from gemini_classify.py, and why:
  * no tie-breaking rules. They exist to pick one winner; here they would only
    teach the model to throw a valid topic away.
  * no few-shot from train.csv. Every example there carries exactly one label, so
    it would pull the model back to single answers. The examples below are invented
    (this repo is public) and must not be copied into the gold set.
  * the description body is part of the input. "Substantial or only mentioned?"
    usually cannot be decided from a headline.

The model does not see `new_category`: an independent answer is what makes a
disagreement between the two useful as a review list.
"""

from __future__ import annotations

import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "scripts")]

from build_shorts_dataset import (  # noqa: E402
    description_hashtags, strip_boilerplate, title_only)
from gemini_classify import CLASSES, DEFAULT_MODEL, generate_json  # noqa: E402

# Bump on ANY change to the prompt, examples or input text: it is stored with each
# row, and it is the only way to tell which rows an old prompt produced.
PROMPT_VERSION = "topics-p4"
MAX_TOPICS = 3
DESC_MAX_CHARS = 1200

SYSTEM_INSTRUCTION = """\
You are a precise news-tagging engine for TaiwanPlus, an English-language
Taiwanese news outlet. For each video, list EVERY category the story is
SUBSTANTIALLY about: at least 1, at most 3, most important first.

CATEGORIES:

- International Relations: relations and events involving countries other than the
  US and China - wars, regional and global politics, international organizations,
  and Taiwan's diplomacy with allies, Europe, Japan, Southeast Asia, the UN.
  A Taiwanese company investing or building abroad is NOT International Relations.
- Tech and Business: ALL economic content - companies, the tech and chip industry,
  AI, markets, macroeconomy, interest rates, trade and tariffs.
- Culture and Lifestyle: arts, entertainment, travel, food, sports, festivals,
  education (schools, universities, students),
  indigenous and Taiwan-specific culture. A sports or pride EVENT is here, not
  Social and Rights, unless the story is about a law or a rights dispute.
- China Relations: China (PRC), Hong Kong or cross-strait relations - including
  Chinese military or coast guard activity around Taiwan, and Chinese pressure on
  Taiwan or on other countries over Taiwan. Also when the US or anyone else is
  talking about or dealing with China: US-China relations are both US Relations
  and China Relations.
- Military: armed forces, weapons, arms sales, defense budgets, military drills,
  incursions by warplanes or warships, defense strategy, combat operations.
  ALWAYS include Military when warplanes, warships, drills, weapons, arms sales or
  a defense budget is what the story is about, whoever is acting and even if the
  angle is political or diplomatic.
  Coast guard patrols, standoffs and expulsions are NOT Military by themselves,
  and neither is equipment for the coast guard or other civilian sea agencies.
- Social and Rights: labor, human rights, crime and courts, public
  health, LGBTQ rights, indigenous rights, migration, non-economic public policy.
  An arrest, charge or sentence is not enough: when the case is about espionage,
  infiltration, smuggling or export controls, tag what the case is about instead.
- Politics: DOMESTIC Taiwan politics - elections, the legislature, parties,
  government structure and appointments. Also national security cases inside
  Taiwan: espionage, infiltration, united front work (with China Relations).
- Environment and Climate: climate, natural disasters, weather, environmental
  policy, wildlife, energy policy.
- US Relations: the US government or US politics as an actor, US policy toward
  Taiwan, China or others, Taiwan-US relations. A US government action toward
  another country counts even when Taiwan is not involved: tag it together with
  International Relations.

HOW TO DECIDE - apply this test to each category separately:
  "If everything about this category were removed, would the story lose an
  essential part of what it reports?"
  Yes -> include it. No -> leave it out.

INCLUDE a category when it is what happened, who did it, who it was done to, or
the main reason the story matters.

DO NOT include a category when it is only:
- background or context ("amid tensions with China", "a key US ally");
- a passing reaction or a closing line;
- the nationality of a person or company, or where something took place;
- the means or the consequence of the story rather than its subject (a court case,
  a price effect, a disputed location);
- a tag or hashtag with no support in the title or description. Tags are applied
  loosely by the channel; treat them as hints, never as evidence on their own.

Most stories have ONE topic. Use two when both are essential. Three is rare: before
adding a third, check that the first two do not already describe the story. Do not add a category to
be safe.

EXAMPLES:
- "Washington Clears Sale of Rocket Launchers to Taipei" -> US Relations, Military
  (a US decision, about weapons)
- same story, last line "Beijing condemned the sale" -> still US Relations,
  Military (a closing reaction is not essential)
- "Nine Chinese Fighter Jets Cross Strait Median Line" -> China Relations, Military
- "New US Tariffs Hit Taiwan Machine-Tool Makers" -> US Relations, Tech and Business
- "Opposition Lawmakers Block Submarine Budget" -> Politics, Military
- "Chipmaker Posts Record Quarter Despite US Tariff Worries" -> Tech and Business
  (tariffs are only context)
- "Engineer Charged With Selling Chip Secrets to Chinese Firm" -> Tech and Business,
  China Relations (the trial is only the means)
- "Village Chief Convicted of Taking Beijing Money To Sway Votes" -> China
  Relations, Politics
- "Treasury Chief Calls Ties With Beijing Steady Before Talks" -> US Relations,
  China Relations
- "US Destroyer Sails Through Taiwan Strait" -> US Relations, Military
- "Tokyo and Manila Sign Troop Access Pact" -> International Relations, Military
- "Night Market Vendors Celebrate Lantern Festival" -> Culture and Lifestyle

Return the schema: `topics` ordered by importance, and one short sentence of
`reasoning` naming why each topic is essential.\
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {"type": "array", "minItems": 1, "maxItems": MAX_TOPICS,
                   "items": {"type": "string", "enum": CLASSES}},
        "reasoning": {"type": "string"},
    },
    "required": ["topics", "reasoning"],
}

# Everything from the reporter credit / hashtag block on is channel boilerplate.
_BOILERPLATE_START = re.compile(
    r"📹|\bReporter\(s\)|#TaiwanPlus|TaiwanPlus\s*[｜|]\s*https?://|Connect with TaiwanPlus", re.I)


def description_body(description, max_chars: int = DESC_MAX_CHARS) -> str:
    """The editorial copy only: cut at the credit/hashtag block, URLs removed."""
    if description is None or (isinstance(description, float) and pd.isna(description)):
        return ""
    text = _BOILERPLATE_START.split(str(description), maxsplit=1)[0]
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0]


def topic_tags(tags, description) -> str:
    """Channel tags + topical description hashtags, comma-separated, no boilerplate."""
    listed = [] if tags is None or isinstance(tags, float) else [str(t) for t in tags]
    kept = [t.strip() for t in strip_boilerplate(", ".join(listed)).split(",") if t.strip()]
    seen = {t.lower().replace(" ", "") for t in kept}
    for h in description_hashtags(description).split():
        if h.lower() not in seen and h.lower() != "taiwan":
            seen.add(h.lower())
            kept.append(h)
    return ", ".join(kept)


def build_text(title, tags, description) -> str:
    parts = [f"TITLE: {title_only(title)}"]
    body = description_body(description)
    if body:
        parts.append(f"DESCRIPTION: {body}")
    tag_text = topic_tags(tags, description)
    if tag_text:
        parts.append(f"TAGS: {tag_text}")
    return "\n".join(parts)


def clean_topics(raw) -> list[str]:
    """Valid classes only, order kept, duplicates dropped, capped at MAX_TOPICS."""
    out: list[str] = []
    for t in raw if isinstance(raw, list) else []:
        if t in CLASSES and t not in out:
            out.append(t)
    return out[:MAX_TOPICS]


def label_one(client, model: str, text: str) -> tuple[list[str], str]:
    """([], "ERROR: ...") on failure — an empty list is never a real answer."""
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION, temperature=0.0,
        response_mime_type="application/json", response_schema=RESPONSE_SCHEMA)
    try:
        data = generate_json(client, model, f"Tag this video:\n\n{text}", config)
        topics = clean_topics(data.get("topics"))
        if not topics:
            return [], f"ERROR: no valid topic in {data!r}"[:300]
        return topics, str(data.get("reasoning", ""))
    except Exception as e:  # noqa: BLE001 — one bad row must not end the run
        return [], f"ERROR: {type(e).__name__}: {e}"[:300]


def run(texts: list[str], client, *, model: str = DEFAULT_MODEL,
        workers: int = 8) -> tuple[list[list[str]], list[str]]:
    """(topics, reasoning) per text, in input order."""
    topics: list[list[str]] = [[] for _ in texts]
    reasons = [""] * len(texts)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(label_one, client, model, t): i for i, t in enumerate(texts)}
        for done, fut in enumerate(as_completed(futures), 1):
            i = futures[fut]
            topics[i], reasons[i] = fut.result()
            if done % 250 == 0 or done == len(texts):
                print(f"  topics: {done}/{len(texts)}", flush=True)
    return topics, reasons


def fetch_rows(client, *, where: str = "TRUE", params: list | None = None) -> pd.DataFrame:
    """
    Classified videos with their text. `where` may use c (labels) and m (weekly pull).

    A few dozen videos are not in the weekly pull (set Private, or gone); they fall
    back to the metrics table's title so they still get a topic.
    """
    from google.cloud import bigquery
    from pipeline import config as C

    sql = f"""
        WITH titles AS (
          SELECT video_id, ANY_VALUE(video_title) AS video_title
          FROM `{C.source_ref()}` GROUP BY video_id
        )
        SELECT c.video_id, c.new_category, c.source, c.publish_date,
               COALESCE(m.title, t.video_title) AS title, m.tags, m.description
        FROM `{C.target_ref()}` c
        LEFT JOIN `{C.YT_METADATA_TABLE}` m USING (video_id)
        LEFT JOIN titles t USING (video_id)
        WHERE {where}
        ORDER BY c.publish_date, c.video_id
    """
    cfg = bigquery.QueryJobConfig(query_parameters=params or [])
    return client.query(sql, job_config=cfg).result().to_dataframe()


def model_tag(model: str = DEFAULT_MODEL) -> str:
    level = os.environ.get("GEMINI_THINKING_LEVEL", "low").strip()
    return f"{model}{'-' + level if level else ''}-{PROMPT_VERSION}"
