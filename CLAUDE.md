# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This project classifies TaiwanPlus YouTube news videos into **9 content categories** using a hybrid pipeline: a fine-tuned **DistilBERT** transformer does fast/offline classification, and low-confidence cases are escalated to **Gemini few-shot** — a confidence-gated **cascade**. Training runs in **Google Colab** (GPU) with model artifacts on **Google Drive**; inference, Gemini label-cleaning, and the cascade run as **local Python scripts** in `scripts/`.

**Pipeline evolution (why it looks the way it does):**
1. Started as a single 10-class DistilBERT notebook (incl. a catch-all `Others`).
2. Found the random train/test split leaked future data → inflated accuracy (apparent ~81% → true ~75%). Rebuilt with a **time-based split** ([scripts/build_training_data.py](scripts/build_training_data.py)).
3. Found `International Relations` was a label-noise dumping bucket (source taxonomy maps `Diplomacy`, `Asia-Pacific`, etc. into IR even when the story is really climate/trade/China/US). Used **Gemini few-shot to clean the training labels** ([scripts/clean_labels_gemini.py](scripts/clean_labels_gemini.py)), then retrained. Dropped `Others` from the training target (it was a dumping bucket, not a semantic class).
4. Benchmarked Gemini vs DistilBERT on a **human-verified** test set: Gemini few-shot (0.81) actually beats DistilBERT (0.75) once test-label noise is removed. Adopted a **cascade** ([scripts/classify_cascade.py](scripts/classify_cascade.py)) — DistilBERT for confident rows, Gemini for the rest — reaching ~0.81 while keeping ~60% of traffic offline/free.

## Running the Notebooks

**Training** (`news_classification_model.ipynb`):
- Open in Google Colab with GPU runtime enabled (T4 or better)
- Mount Google Drive in cell 1 to persist model artifacts
- Run all cells sequentially; training takes ~30 min on a T4 GPU
- Trained model is saved to `models/improved_model_distilbert/`

**Inference** (`news_classification.ipynb`):
- Load a pre-trained model from `models/improved_model_distilbert/`
- Point `classify_news_csv()` at any CSV file in `data/`
- Results are written to `results/` as CSV + summary `.txt`
- The final cell post-processes the output with `configs.category_mapping_v2.apply_mapping()` and `to_display_label()` — adds `mapped_category` (schema-corrected target) + `predicted_category_display` / `mapped_category_display` (e.g. `Tech and Business` → `Business and Economy`) to the saved CSV. Requires `configs/` and `scripts/` to be present alongside the notebook (push the whole repo to Drive, not just the notebook).

**Local scripts** (run outside Colab; `models/improved_model_distilbert/` must be the retrained 9-class model — run `python scripts/check_model.py` to confirm):

```
# Production cascade: DistilBERT + low-confidence → Gemini → final labels
python scripts/classify_cascade.py --input data/news.csv          # --threshold 0.80 default; --no-gemini for offline
python scripts/classify_cascade.py --input data/news.csv --threshold 0.70   # cheaper (fewer Gemini calls)

# DistilBERT-only local inference (emits confidence + top-3)
python scripts/distilbert_infer.py --input data/splits/test.csv

# Gemini few-shot classifier (schema defs + few-shot in the prompt)
python scripts/gemini_classify.py --limit 30        # smoke test; omit --limit for full run

# Gemini-assisted label cleaning for retraining (relabels the noisy IR bucket)
python scripts/clean_labels_gemini.py --input data/splits/train.csv
python scripts/apply_review.py --split test         # apply human corrections from the review CSV

# Cascade analysis / threshold sweep (DistilBERT vs Gemini vs cascade)
python scripts/hybrid_cascade.py

# Fill the Excel NewCategory column (backfill new months; see "NewCategory workflow" below)
python scripts/update_excel_newcategory.py            # backfill empty rows with the cascade
```

**Batch post-process existing results** (no model needed):
```
python scripts/postprocess_inference.py --all
# enriched CSVs land in results/postprocessed/
```

**Dependencies**:
```
# Colab (training):
pip install transformers datasets accelerate torch torchvision torchaudio
pip install scikit-learn pandas numpy matplotlib seaborn evaluate imbalanced-learn
# Local scripts (inference / cascade / cleaning):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers google-genai python-dotenv scikit-learn pandas tqdm openpyxl
# Gemini needs GEMINI_API_KEY in .env (gitignored)
# Gemini model: scripts default to `gemini-3.5-flash` (--model to override).
#   `gemini-2.5-flash` is retired for newly-created API keys — it 404s with
#   "no longer available to new users", so all Gemini rows come back as ERROR.
#   The client sets a 60s per-request timeout so one hung socket can't wedge
#   the whole ThreadPoolExecutor run (see scripts/gemini_classify.py:make_client).
```

## Architecture

Three stages — **data prep + label cleaning** (local), **training** (Colab), **cascade inference** (local):

```
[1. DATA PREP + LABEL CLEANING  (local scripts)]
  data/2024-2026新聞YT list.xlsx
       ↓ build_training_data.py   (TIME-BASED split, not random — prevents leakage)
  train / val / test  (data/splits/*.csv), target via configs/category_mapping_v2.py
       ↓ clean_labels_gemini.py   (Gemini few-shot relabels the noisy IR bucket)
       ↓ apply_review.py          (apply human verification of the relabels)
  train_cleaned / val_cleaned / test_cleaned

[2. TRAINING  (news_classification_model.ipynb, Colab GPU)]
  load data/splits/*_cleaned.csv  (cell 2, USE_CLEANED=True)
       ↓ preprocess (clean_title + clean_tag, combined_text, MAX_LEN=256)
       ↓ WeightedTrainer (balanced class weights, label smoothing 0.1, early stop)
  DistilBERT fine-tuned → models/improved_model_distilbert/  (9 classes, no Others)

[3. CASCADE INFERENCE  (classify_cascade.py, local)]
  input CSV
       ↓ distilbert_infer.predict()      DistilBERT pred + confidence (offline, free)
       ↓ confidence >= threshold? ── yes → keep DistilBERT label
                       │ no
                       ↓ gemini_classify  (few-shot, schema defs in prompt)
  final_category (+ display label via to_display_label)
```

**Model**: `distilbert-base-uncased` (DistilBERT, 66M params, 6 layers). Chosen over BERT/RoBERTa for inference speed. `MAX_LEN=256`. **Inference text preprocessing must match training exactly** (`clean_title` strips the `｜TaiwanPlus News` suffix, `clean_tag` strips JSON brackets/quotes) — feeding raw title+Tag drops accuracy ~3-4%. `scripts/distilbert_infer.py` replicates the notebook's cleaning.

**Custom Trainer**: `WeightedTrainer` subclasses Hugging Face `Trainer` to apply `compute_class_weight('balanced')` in the cross-entropy loss. Class weights are also saved as `class_weights.pkl` alongside the model.

**Cascade rationale**: on DistilBERT's low-confidence rows it is essentially guessing (~0.37 acc at conf<0.5) while Gemini holds ~0.55 on the same rows. Routing conf<0.80 to Gemini (~40% of rows) lifts accuracy from 0.75 → 0.81 on the human-verified test set. A key caveat: DistilBERT can be *confidently wrong* on out-of-distribution text (e.g., Shorts) — there the confidence gate is unreliable, so use **pure Gemini** rather than the cascade.

## Data & Model Artifacts

| Path | Contents |
|---|---|
| `data/2024-2026新聞YT list.xlsx` | Master workbook. Sheet `video_report_TaiwanPlusNews_V_v` = raw videos (the `NewCategory` column is a **VLOOKUP formula** from the `newcategory` sheet — never write it directly); sheet `newcategory` = the classified-label source |
| `data/splits/{train,val,test}.csv` | Time-based splits (built by `build_training_data.py`) |
| `data/splits/{train,val,test}_cleaned.csv` | Gemini-cleaned + human-verified labels (used for retraining/eval) |
| `data/splits/*_clean_audit.csv` | Provenance for every relabel (original → gemini, confidence, reason) |
| `models/improved_model_distilbert/` | SafeTensors weights, tokenizer, `label_encoder.pkl` (9 classes), `class_weights.pkl` |
| `results/distilbert/`, `results/gemini/`, `results/cascade/`, `results/hybrid/` | Per-stage prediction outputs |

## Target Schema (9 Classes)

The pipeline collapses 50+ raw `ContentCategoryName` values into **9 target classes** via `configs/category_mapping_v2.py` (source→target mapping) plus Gemini relabeling of the noisy `International Relations` bucket. The mapping must stay consistent with `label_encoder.pkl` — changing class names or adding classes requires retraining.

**`Others` was removed from the training target.** It was a catch-all dumping bucket (show segments / unmapped sources), not a semantic class, and it inflated as a sink for anything uncertain. It now exists only as an *inference-time signal*: low-confidence predictions are flagged for review rather than forced into a class. See the note under the class list below.

**Naming clarification**: `Tech and Business` covers more than its name suggests — it is the bucket for **all economic content**, including macroeconomy and monetary policy (sources `Economy` + `Business` + `Technology and Science` all merge here). The user-facing display name is **`Business and Economy`** — applied via `configs.category_mapping_v2.to_display_label()` as a post-processing step. The internal class name in `label_encoder.pkl` stays `Tech and Business`; only downstream displays are renamed, so no retraining is required.

### Class definitions

Each entry: **scope** (what belongs), **source categories mapped here**, **boundary with adjacent classes**.

#### 1. International Relations
- **Scope**: International and diplomatic news whose primary axis is **not specifically a Taiwan-US or Taiwan-China bilateral relationship**. Covers (a) third-country events — wars, regional/global politics, diplomacy between other countries, international organizations — **and** (b) **Taiwan's own diplomacy and participation with the rest of the world**: allies, Europe, Japan, the UN and international forums, representative offices, passport/visa matters, a Taiwanese leader's overseas engagement.
- **Sources**: `Asia-Pacific`, `Europe`, `Middle East`, `War in Ukraine`, `Africa`, `Diplomacy`, `Special Report`, `World News`
- **Boundary**:
  - **Taiwan as actor does NOT exclude this class.** The earlier "not centered on Taiwan" wording overreached — it was only meant to push *Taiwan-US* and *Taiwan-China* bilateral stories into their specific classes, not to evict all of Taiwan's international activity (which, for a Taiwanese outlet, is most of `Diplomacy`). Only a US- or China-specific counterpart moves a story out.
  - vs `US Relations`: counterpart is specifically the US, or a US actor (Trump / Biden / Pentagon / State Dept) is the primary subject → `US Relations`.
  - vs `China Relations`: counterpart is China/PRC, Hong Kong, or cross-strait → `China Relations`. Mention only → here.
  - vs `Politics`: a Taiwanese leader's **overseas** trip / foreign engagement → here; **domestic** Taiwan politics (elections, legislature, parties) → `Politics`.
  - vs `Military`: Hot conflicts (Ukraine, Gaza) stay here unless the story is purely about weapons systems, defense procurement, or military doctrine.

#### 2. Tech and Business *(display name: Business and Economy)*
- **Scope**: Corporate news (earnings, M&A, IPO), tech industry (Nvidia, TSMC, AI), markets (stocks, oil, FX), **macroeconomy and monetary policy (Fed, interest rates, inflation, GDP)**, international trade (commercial side).
- **Sources**: `Economy`, `Business`, `Technology and Science`
- **Boundary**:
  - vs `US Relations`: Trade as political instrument (`Taiwan-US Trade and Tariffs` driven by Trump policy) → `US Relations`. Trade as commerce (corporate adjustment to tariffs) → here.
  - vs `Politics`: Fed chair appointment by Trump → `US Relations` (political actor primary). Fed policy decision → here.
  - vs `Environment and Climate`: Energy company earnings → here. Energy policy / emissions → `Environment and Climate`.

#### 3. Culture and Lifestyle
- **Scope**: Arts, entertainment, travel, food, sports, indigenous and Taiwan-specific culture.
- **Sources**: `Arts and Entertainment`, `Travel and Food`, `Taiwan Culture`, `Sports`
- **Boundary**:
  - vs `Social and Rights`: Cultural events about LGBTQ pride → here. LGBTQ rights/legislation → `Social and Rights`.

#### 4. China Relations
- **Scope**: Stories where China (PRC), Hong Kong, or cross-strait relations is the primary subject.
- **Sources**: `China`, `Hong Kong`, `Taiwan-China Relations`, `US-China Relations` (when China-side framing dominates)
- **Boundary**:
  - vs `US Relations`: `US-China Relations` is a judgment call — if the framing is US action toward China → `US Relations`; if it's China's response/posture → here. Default to **`US Relations`** when ambiguous (diagnostic shows model agrees: 85.7% of source `US-China Relations` → `US Relations`).
  - vs `Military`: PLA/Chinese military hardware stories → `Military`. PLA actions in Taiwan Strait → `China Relations`.

#### 5. Military
- **Scope**: Defense procurement, military doctrine, weapons systems, military exercises, defense strategy documents.
- **Sources**: `Military`
- **Boundary**:
  - vs `International Relations`: Wars in progress as geopolitical events → `International Relations`. Defense industry / military hardware → here.
  - vs `US Relations`: US defense strategy / Pentagon announcements → `US Relations` when politically framed; here when capability-focused.

#### 6. Social and Rights
- **Scope**: Domestic social issues, labor, human rights, public policy (non-economic), education, crime, public health, LGBTQ rights, indigenous issues.
- **Sources**: `Labor Affairs`, `Human Rights`, `Public Policy`, `Education`, `Crime`, `Health`, `LGBTQ`, `Indigenous Issues`
- **Boundary**:
  - vs `Politics`: Policy debate as electoral / partisan event → `Politics`. Policy as social impact story → here.

#### 7. Politics
- **Scope**: Domestic Taiwan politics, elections, legislative process, political party activity, government structure.
- **Sources**: `Politics`
- **Boundary**:
  - vs `US Relations`: Taiwan politicians visiting the US → context-dependent. If Taiwan domestic political angle dominates → here.
  - vs `Social and Rights`: See above.

#### 8. Environment and Climate
- **Scope**: Climate change, natural disasters, environmental policy, wildlife, energy (especially renewables and Taiwan's energy transition).
- **Sources**: `Climate and Natural Disasters`, `Environment`, `Animals`, `Powering Taiwan`

#### 9. US Relations
- **Scope**: US as primary actor — US domestic politics, US foreign policy actions (especially affecting Taiwan), Taiwan-US bilateral relations, US-China bilateral when US-framed.
- **Sources**: `Americas` (now narrowed to pure US domestic in 2026+), `Taiwan-U.S. Relations` / `Taiwan-US Relations`, `US-China Relations`, `Taiwan-US Trade and Tariffs`, `DC Insiders`
- **Boundary**: see `International Relations`, `China Relations`, `Tech and Business` entries above.

#### ~~10. Others~~ — REMOVED from the training target
- **Status**: No longer a class the model can predict. The retrained `label_encoder.pkl` has only the 9 classes above. `Others` was a catch-all for show-segment containers and unmapped/promotional content — a label-noise sink, not a semantic category.
- **What replaced it**: (a) at the **data level**, newscasts/show segments are excluded from classification by the row filter (see *NewCategory workflow*), so they never need an `Others` label; (b) at the **inference level**, a genuinely-uncertain prediction surfaces as **low `confidence_score`** (flag for review) instead of being forced into `Others`.
- **Legacy**: `configs/category_mapping_v2.py` still maps show-segment sources (`Zoom In Zoom Out`, `Year of the Horse`, `Other`, …) to `Others` for *auditing* old inference output, but the model itself never emits it.

### Tie-breaking rules

When a story plausibly fits two classes, apply in order:
1. **Primary actor wins**: who is the news *about*, not who is mentioned. "Trump warns Iran" → `US Relations`, not `International Relations`.
2. **Action vs commentary**: a political *action* by US → `US Relations`. Analysis/commentary on a foreign event → `International Relations`.
3. **Default for `US-China Relations`** → `US Relations` (matches model behavior; reduces conflict).
4. **Taiwan diplomacy by counterpart**: Taiwan-US → `US Relations`; Taiwan-China / cross-strait → `China Relations`; Taiwan with any *other* country, ally, or international body → `International Relations` (**not** `Politics`, which is domestic only).

## Schema Version History

The source `ContentCategoryName` taxonomy used by TaiwanPlus changed between 2025/12 and 2026/01. Both versions need to coexist in the mapping for any retraining that mixes pre-/post-2026 data.

### v1 — 2024/07 – 2025/12 (training data era)

Source categories mapped to target in `recategorize_data()` (see training notebook cell 3). Unmapped sources fall to `Others`.

### v2 — 2026/01 onwards (used for inference, label cleaning, and retraining)

Changes from v1:
- `Asia-Pacific` narrowed from "all Asia" to "pure Asian international news" — same target (`International Relations`)
- `Americas` narrowed from "Western Hemisphere + US foreign interactions" to "pure US domestic" — same target (`US Relations`)
- **New source `International News`** consolidating `Africa` + `Middle East` + US-foreign-interactions previously in `Americas`. Per diagnostic: **58% International Relations + 24% US Relations + 8% Tech and Business** — requires a **two-layer splitter** (`scripts/international_news_splitter.py`):
  1. If model predicts a non-{US Relations, International Relations} class (Tech and Business, Military, Environment, etc.) → keep it unconditionally
  2. Otherwise → keyword route: title contains US-actor pattern (Trump, Pentagon, Washington, `US <verb>`, `US-led`, ...) → `US Relations`; else → `International Relations`
- **New sources** all needing mapping decisions:
  - `Taiwan-US Relations` → `US Relations` (matches diagnostic: 66% predicted as US Relations)
  - `US-China Relations` → `US Relations` (per tie-breaking rule #3; diagnostic: 86%)
  - `Taiwan-US Trade and Tariffs` → `US Relations` (political framing)
  - `DC Insiders` → `US Relations`
  - `Zoom In Zoom Out` → `Others` (show segment)
  - `Year of the Horse` → `Others` (seasonal segment)
  - `Other` → `Others`

**Implementation status**:
- `configs/category_mapping_v2.py` — unified v1+v2 source→target mapping. Auto-selects version by `time_published` per row. Use `apply_mapping(df)` for DataFrames or `route_to_target(source, date, title, model_pred)` per row.
- `scripts/international_news_splitter.py` — keyword + model-pred two-layer splitter for `International News`. Called automatically by `category_mapping_v2` when source is `International News`.
- Coverage: all 49 source categories observed in `data/2024-2026新聞YT list.xlsx` are mapped (see `python configs/category_mapping_v2.py` validation output).

## Key Design Decisions

- **Time-based split (not random)**: train = 2024/07–2025/10, val = 2025/11–12, test = 2026/01+. A random split leaked near-duplicate / same-period stories across train and test, inflating accuracy to an apparent ~81%; the honest out-of-distribution number is ~0.75. Built by `scripts/build_training_data.py`.
- **Gemini-assisted label cleaning**: the source→target mapping dumped `Diplomacy`/`Asia-Pacific`/`International News` into `International Relations` even when the story was really climate/trade/China/US. Gemini few-shot relabeled that bucket (~459 train rows), then DistilBERT was retrained on the cleaned labels → **+2.2pts** on the human-verified test set (0.731 → 0.753). `scripts/clean_labels_gemini.py` + `scripts/apply_review.py`.
- **Confidence-gated cascade**: DistilBERT for confident rows, Gemini for `confidence_score < 0.80`. ~0.75 (DistilBERT alone) / 0.81 (Gemini alone) / **0.81 (cascade)** on human-verified test, with only ~40% of rows hitting the paid API. `scripts/classify_cascade.py`.
- **Honest benchmark vs Gemini**: on *noisy* source-derived labels DistilBERT (0.76) appeared to beat Gemini (0.69), but that gap was a test-label artifact — Gemini was being penalized for *correctly* re-routing mislabeled rows. On the human-verified test set Gemini (0.81) **beats** DistilBERT (0.75); even on the non-circular subset Gemini keeps a +2.5pt edge. See `memory` / `results/`.
- **Combined text input**: `video_title + " " + Tag`, concatenated and cleaned before tokenization (see *Architecture*).
- **Class weighting**: `compute_class_weight('balanced')` in the loss (not oversampling) for the imbalanced distribution (cleaning reduced the max/min ratio from ~3.6× to ~2.3×).
- **Label smoothing** 0.1 and **early stopping** `patience=3` on val loss (best checkpoint restored).
- **Baseline comparison**: Logistic Regression (TF-IDF, ngram 1–3) and Random Forest (200 trees) in the same notebook; DistilBERT outperforms both.

## NewCategory workflow (filling the Excel)

To (re)fill the `NewCategory` column for new horizontal videos:

- **Eligible rows only**: `type == "video"` AND `program` NOT in {`What's Up Taiwan`, `TaiwanPlus News`, `Here's What Happened`} AND `ProgramName != "Newscasts"`. The reliable newscast signal is the `program` column (`ProgramName` is inconsistently filled). Shorts (`type == "Shorts"`) and NaN-type rows are excluded.
- **Run** `python scripts/update_excel_newcategory.py` (default `--scope backfill` = only empty rows; `--scope all` re-labels everything). It outputs a `newcategory`-schema CSV to `results/cascade/`.
- **Merge**: paste the output at the bottom of the `newcategory` sheet (the VLOOKUP source) — never write the main sheet's formula column with openpyxl (it strips every formula's cached value workbook-wide).
- **Shorts**: classify with **pure Gemini** (`gemini_classify.py`), not the cascade — DistilBERT is out-of-distribution on Shorts text and its confidence is unreliable.
